import cv2
import numpy as np
from pathlib import Path
import argparse
import logging
import warnings
import time
import uuid
import base64
import os
from typing import List, Dict, Optional, Tuple, Union
from collections import deque, defaultdict
import re
import requests
import io

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Region-agnostic but somewhat sensible patterns for license plates
_PLATE_PATTERNS = [
    re.compile(r'^[A-Z]{2}\d{1,2}[A-Z]{1,2}\d{3,4}$'),
    re.compile(r'^[A-Z]{1,3}\d{1,4}[A-Z]{0,2}$'),
    re.compile(r'^[A-Z0-9]{6,10}$'),
]


def rotate_bound(image: np.ndarray, angle: float) -> np.ndarray:
    (h, w) = image.shape[:2]
    (cX, cY) = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D((cX, cY), angle, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    newW = int((h * sin) + (w * cos))
    newH = int((h * cos) + (w * sin))
    M[0, 2] += (newW / 2) - cX
    M[1, 2] += (newH / 2) - cY
    return cv2.warpAffine(image, M, (newW, newH), flags=cv2.INTER_LANCZOS4)

def crop_black_border(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    x, y, w, h = cv2.boundingRect(thresh)
    return image[y:y+h, x:x+w]

def clamp_bbox(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(w - 1, int(x1)))
    x2 = max(0, min(w - 1, int(x2)))
    y1 = max(0, min(h - 1, int(y1)))
    y2 = max(0, min(h - 1, int(y2)))
    return x1, y1, x2, y2

def iou(boxA: List[int], boxB: List[int]) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA + 1)
    interH = max(0, yB - yA + 1)
    interArea = interW * interH
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
    denom = float(boxAArea + boxBArea - interArea)
    if denom <= 0:
        return 0.0
    return interArea / denom

# Optional WBF import
try:
    from ensemble_boxes import weighted_boxes_fusion
    _HAS_WBF = True
except Exception:
    _HAS_WBF = False

# EasyOCR import with fallback
try:
    import easyocr
    _HAS_EASYOCR = True
except ImportError:
    _HAS_EASYOCR = False
    logger.warning("EasyOCR not available.")

class BestLicensePlatePipeline:
    def __init__(
        self,
        detector_path: Union[str, Path] = 'models/detection/best1.pt',
        use_gpu: bool = True,
        conf: float = 0.45,
        imgsz: int = 960,
        results_root: Union[str, Path] = 'pipeline_results',
        enable_preprocessing: bool = True,
        enable_tta: bool = True,
        half_precision: bool = True,
        track_iou_thresh: float = 0.5,
        track_history: int = 9,
        # New toggles
        dual_pass: bool = False,  # Disabled by default for stability
        dual_pass_threshold: float = 0.02,
        use_wbf: bool = False,  # Disabled by default for stability
        tracker_type: str = "none",
        # CHANGED: No automatic rectification by default
        rectify_mode: str = "none",  # "none" means no automatic rectification
        tile_highres: bool = False,
        # Preprocessing options - KEPT FOR ADVERSE CONDITIONS
        use_bilateral_for_detection: bool = False,
        use_deblur: bool = True,
        use_derain: bool = True,
        derain_strength: float = 0.7,
        # OCR selection - UPDATED FOR PLATE RECOGNIZER
        primary_ocr: str = "plate_recognizer",
        use_ocr_fallback: bool = True,
        # NEW: User control parameters
        auto_rectify: bool = False,  # User control for rectification
        auto_zoom: bool = False,     # User control for zooming
        # Plate Recognizer configuration
        plate_recognizer_api_key: str = None,
        plate_recognizer_regions: List[str] = None,
        plate_recognizer_endpoint: str = "https://api.platerecognizer.com/v1/plate-reader/",
        manual_rotation_angle=0.0,
    ):
        import torch
        self.device = 'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'
        logger.info(f"Device: {self.device}")

        # Detector
        detector_path = Path(detector_path)
        if not detector_path.exists():
            raise FileNotFoundError(f"Detector not found: {detector_path}")
        from ultralytics import YOLO
        self.detector = YOLO(str(detector_path))
        logger.info(f"Loaded detector: {detector_path.name}")
        try:
            self.detector.to(self.device)
            if self.device == 'cuda' and half_precision:
                try:
                    if hasattr(self.detector, 'model'):
                        self.detector.model.half()
                except Exception:
                    logger.debug('Half precision not applied')
        except Exception as e:
            logger.warning(f"Could not move detector to device: {e}")

        # OCR Configuration
        self.primary_ocr = primary_ocr.lower()
        self.use_ocr_fallback = use_ocr_fallback
        
        # Plate Recognizer config
        self.plate_recognizer_api_key = plate_recognizer_api_key
        self.plate_recognizer_regions = plate_recognizer_regions or []
        self.plate_recognizer_endpoint = plate_recognizer_endpoint
        
        # Initialize OCR engines
        self._init_ocr_engines(use_gpu)

        # Params
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.enable_preprocessing = bool(enable_preprocessing)
        self.enable_tta = bool(enable_tta)
        self.half_precision = bool(half_precision)
        self.track_iou_thresh = float(track_iou_thresh)
        self.track_history = int(track_history)

        # New params - with stability-focused defaults
        self.dual_pass = bool(dual_pass)
        self.dual_pass_threshold = float(dual_pass_threshold)
        self.use_wbf = bool(use_wbf and _HAS_WBF)
        self.tracker_type = tracker_type.lower().strip()
        self.rectify_mode = rectify_mode.lower().strip()
        self.tile_highres = bool(tile_highres)
        self.use_bilateral_for_detection = bool(use_bilateral_for_detection)
        self.use_deblur = bool(use_deblur)
        self.use_derain = bool(use_derain)
        self.derain_strength = float(max(0.0, min(1.0, derain_strength)))
        self.manual_rotation_angle = float(manual_rotation_angle)
        
        # NEW: User control parameters
        self.auto_rectify = bool(auto_rectify)
        self.auto_zoom = bool(auto_zoom)

        # Results
        self.results_root = Path(results_root)
        self.results_root.mkdir(parents=True, exist_ok=True)
        self.session_id = uuid.uuid4().hex[:8]
        self.session_dir = self.results_root / f"run_{self.session_id}"
        self.session_dir.mkdir(parents=True, exist_ok=True)

        # Tracker state
        self._tracker_state = None
        # Bbox stabilization for video
        self._previous_bboxes = deque(maxlen=5)

        # Warmup
        self._warmup()

    def _init_ocr_engines(self, use_gpu: bool):
        """Initialize OCR engines with Plate Recognizer support"""
        gpu_flag = (self.device == 'cuda')
        
        # Initialize Plate Recognizer
        self.plate_recognizer_available = False
        if self.plate_recognizer_api_key:
            try:
                # Test that requests are available
                import requests
                self.plate_recognizer_available = True
                logger.info("Plate Recognizer API configured successfully")
            except ImportError:
                logger.warning("Requests library not available for Plate Recognizer")
        else:
            logger.warning("Plate Recognizer API key not provided")

        # Initialize EasyOCR as primary or fallback
        self.easy_reader = None
        if (_HAS_EASYOCR and 
            (self.primary_ocr == "easyocr" or 
             (self.use_ocr_fallback and not self.plate_recognizer_available))):
            try:
                try:
                    self.easy_reader = easyocr.Reader(['en'], gpu=gpu_flag, 
                                                     allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
                except TypeError:
                    self.easy_reader = easyocr.Reader(['en'], gpu=gpu_flag)
                logger.info("EasyOCR initialized successfully")
            except Exception as e:
                logger.error(f'EasyOCR init failed: {e}')
                if self.primary_ocr == "easyocr":
                    raise

        if not self.plate_recognizer_available and self.easy_reader is None:
            raise RuntimeError("No OCR engine could be initialized")

    def _warmup(self):
        """Warm up both detection and OCR models"""
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        try:
            self.detector(dummy, conf=self.conf, imgsz=640)
        except Exception:
            pass
        
        # Warm up OCR
        try:
            
                
            if self.easy_reader is not None:
                self.easy_reader.readtext(cv2.cvtColor(dummy, cv2.COLOR_BGR2RGB))
        except Exception:
            pass

    def _load_image(self, image_input: Union[str, Path, np.ndarray]) -> Optional[np.ndarray]:
        """Load image from various input types"""
        if isinstance(image_input, np.ndarray):
            return image_input
        p = Path(image_input)
        if not p.exists():
            logger.error(f"Image not found: {image_input}")
            return None
        img = cv2.imread(str(p))
        if img is None:
            with open(p, 'rb') as f:
                arr = np.frombuffer(f.read(), dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            logger.error(f"Failed to load image: {p}")
            return None
        return img

    def _gamma(self, img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
        """Apply gamma correction to image"""
        inv = 1.0 / max(1e-6, gamma)
        table = np.array([((i / 255.0) ** inv) * 255 for i in np.arange(256)]).astype('uint8')
        return cv2.LUT(img, table)

    def _unsharp_mask(self, img: np.ndarray, ksize: int = 5, amount: float = 1.0) -> np.ndarray:
        """Apply unsharp masking to enhance edges"""
        blur = cv2.GaussianBlur(img, (ksize, ksize), 0)
        sharp = cv2.addWeighted(img, 1 + amount, blur, -amount, 0)
        return sharp

    def _global_variants(self, image: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        """Generate multiple preprocessing variants for robust detection"""
        variants: List[Tuple[str, np.ndarray]] = [("orig", image.copy())]
        try:
            # CLAHE in LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            merged = cv2.merge((cl, a, b))
            variants.append(("clahe", cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)))
            
            # Gamma correction
            variants.append(("gamma_085", self._gamma(image, 0.85)))
            variants.append(("gamma_125", self._gamma(image, 1.25)))
            
            # HSV histogram equalization
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            v_eq = cv2.equalizeHist(v)
            hsv_eq = cv2.merge((h, s, v_eq))
            variants.append(("heq_v", cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)))
            
            # Bilateral filter
            if self.use_bilateral_for_detection:
                variants.append(("bilateral", cv2.bilateralFilter(image, 5, 30, 30)))
            
            # Unsharp masking
            variants.append(("unsharp", self._unsharp_mask(image, 5, 0.8)))
            
            # Otsu thresholding
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append(("otsu", cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)))
            
            # Adaptive thresholding
            adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                            cv2.THRESH_BINARY, 11, 2)
            variants.append(("adaptive", cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR)))
            
            # Deblurring if enabled
            if self.use_deblur:
                deblurred = self._deblur_image(image)
                if deblurred is not None:
                    variants.append(("deblur", deblurred))
            
            # Rain removal if enabled
            if self.use_derain:
                derained = self._derain_image(image)
                if derained is not None:
                    variants.append(("derain", derained))
                    
        except Exception as e:
            logger.debug(f"Variant generation issue: {e}")
        return variants

    def _derain_image(self, img: np.ndarray) -> Optional[np.ndarray]:
        """Remove rain streaks from image using morphological operations"""
        try:
            h, w = img.shape[:2]
            min_dim = min(h, w)
            
            # Adaptive parameters based on image resolution
            base_kernel_size = max(3, int(min_dim / 200))
            vertical_length = max(3, int(h / 100))
            vertical_length = min(vertical_length, 15)
            
            # Convert to grayscale for rain streak detection
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
            
            # Morphological opening to detect rain streaks
            kernel_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_length))
            kernel_diagonal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            
            opened_vertical = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_vertical)
            opened_diagonal = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_diagonal)
            
            # Weighted combination based on strength parameter
            opened = cv2.addWeighted(
                opened_vertical,
                self.derain_strength,
                np.maximum(opened_vertical, opened_diagonal),
                1.0 - self.derain_strength,
                0
            )
            
            # Additional closing operation for heavy rain
            if self.derain_strength > 0.7:
                kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                opened = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=1)
            
            # Guided filter for edge-preserving rain removal
            derained_guided = self._guided_filter_rain_removal(
                img if len(img.shape) == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(opened, cv2.COLOR_GRAY2BGR) if len(img.shape) == 3 else img
            )
            
            # Frequency domain approach for final refinement
            if len(img.shape) == 3:
                rain_layer = cv2.absdiff(img, derained_guided)
                
                d = max(5, int(min_dim / 150))
                d = min(d, 9)
                sigma_color = int(30 + self.derain_strength * 40)
                sigma_space = int(30 + self.derain_strength * 40)
                
                rain_removed = cv2.bilateralFilter(rain_layer, d, sigma_color, sigma_space)
                
                rain_weight = 0.3 + self.derain_strength * 0.5
                derained = cv2.subtract(
                    img.astype(np.float32),
                    (rain_removed * rain_weight).astype(np.float32)
                )
                derained = np.clip(derained, 0, 255).astype(np.uint8)
                
                # Final enhancement with CLAHE
                lab = cv2.cvtColor(derained, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                
                clip_limit = 1.5 + self.derain_strength * 1.5
                tile_size = max(4, int(min_dim / 100))
                tile_size = min(tile_size, 16)
                
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
                l_enhanced = clahe.apply(l)
                derained = cv2.merge((l_enhanced, a, b))
                derained = cv2.cvtColor(derained, cv2.COLOR_LAB2BGR)
            else:
                derained = derained_guided
            
            return derained
            
        except Exception as e:
            logger.debug(f"Rain removal failed: {e}")
            return None

    def _guided_filter_rain_removal(self, img: np.ndarray, guide: np.ndarray) -> np.ndarray:
        """Simplified guided filter for rain removal"""
        try:
            h, w = img.shape[:2]
            min_dim = min(h, w)
            
            # Adaptive bilateral filter parameters
            d = max(5, int(min_dim / 200))
            d = min(d, 9)
            
            # Adjust sigma values based on rain removal strength
            sigma_color = int(40 + self.derain_strength * 30)
            sigma_space = int(40 + self.derain_strength * 30)
            
            # Convert to float for processing
            img_f = img.astype(np.float32) / 255.0
            guide_f = guide.astype(np.float32) / 255.0 if len(guide.shape) == 3 else None
            
            if len(img.shape) == 3:
                # For color images, process each channel
                if guide_f is not None and len(guide_f.shape) == 3:
                    guide_gray = cv2.cvtColor(guide_f, cv2.COLOR_BGR2GRAY)
                else:
                    guide_gray = cv2.cvtColor(img_f, cv2.COLOR_BGR2GRAY) if len(img_f.shape) == 3 else img_f
                
                result = np.zeros_like(img_f)
                
                # Adaptive blending weights based on strength
                filter_weight = 0.6 + self.derain_strength * 0.3
                original_weight = 1.0 - filter_weight
                
                for c in range(3):
                    channel = img_f[:, :, c]
                    
                    # Use bilateral filter with adaptive parameters
                    filtered = cv2.bilateralFilter(
                        (channel * 255).astype(np.uint8),
                        d, sigma_color, sigma_space
                    ).astype(np.float32) / 255.0
                    
                    # Blend filtered result with original channel
                    blended = filter_weight * filtered + original_weight * channel
                    
                    # Additional guide-based preservation
                    guide_diff = np.abs(channel - guide_gray)
                    preserve_mask = guide_diff > 0.15
                    result[:, :, c] = np.where(
                        preserve_mask,
                        original_weight * channel + filter_weight * filtered,
                        blended
                    )
                
                return (result * 255.0).astype(np.uint8)
            else:
                # Grayscale: use bilateral filter with adaptive parameters
                filtered = cv2.bilateralFilter(img, d, sigma_color, sigma_space)
                return filtered
                
        except Exception:
            # Fallback: simple bilateral filter
            return cv2.bilateralFilter(img, 5, 50, 50)

    def _deblur_image(self, img: np.ndarray) -> Optional[np.ndarray]:
        """Apply deblurring for motion blur and defocus"""
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            variance = np.var(laplacian)
            
            # If variance is very low, image is likely very blurred
            if variance < 50:
                if len(img.shape) == 3:
                    return self._unsharp_mask(img, ksize=9, amount=1.5)
                else:
                    sharpened = self._unsharp_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), ksize=9, amount=1.5)
                    return sharpened
            elif variance < 100:
                # Moderate blur - use standard unsharp masking
                return self._unsharp_mask(img, ksize=5, amount=1.2)
            else:
                # Image already sharp enough
                return None
        except Exception:
            return None

    def _plate_recognizer_ocr_with_conf(self, img_bgr: np.ndarray) -> Tuple[str, float, List[float]]:
        """Perform OCR using Plate Recognizer API with confidence scores"""
        if not self.plate_recognizer_available:
            return "", 0.0, []
        
        try:
            # Convert image to JPEG bytes for API
            success, encoded_image = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not success:
                return "", 0.0, []
            
            image_bytes = encoded_image.tobytes()
            
            # Prepare API request
            headers = {
                'Authorization': f'Token {self.plate_recognizer_api_key}'
            }
            
            files = {
                'upload': ('plate.jpg', io.BytesIO(image_bytes), 'image/jpeg')
            }
            
            data = {}
            if self.plate_recognizer_regions:
                data['regions'] = self.plate_recognizer_regions
            
            # Make API request with timeout
            response = requests.post(
                self.plate_recognizer_endpoint,
                files=files,
                data=data,
                headers=headers,
                timeout=15  # 15 second timeout
            )
            
            if response.status_code in [200, 201]:
                result = response.json()
                
                # Parse response according to official API format
                if 'results' in result and len(result['results']) > 0:
                    plate_data = result['results'][0]
                    plate_text = plate_data.get('plate', '').upper().strip()
                    confidence = plate_data.get('score', 0.0)
                    
                    logger.info(f"Plate Recognizer: Detected '{plate_text}' with confidence {confidence:.3f}")
                    return plate_text, confidence, [confidence]
                else:
                    logger.debug("Plate Recognizer: No license plates found in image")
                    return "", 0.0, []
            else:
                logger.error(f"Plate Recognizer API error: {response.status_code} - {response.text}")
                return "", 0.0, []
                
        except Exception as e:
            logger.error(f"Plate Recognizer request failed: {e}")
            return "", 0.0, []

    def _easy_ocr_with_conf(self, img_bgr: np.ndarray) -> Tuple[str, float, List[float]]:
        """Perform OCR using EasyOCR with confidence scores"""
        if self.easy_reader is None:
            return "", 0.0, []
            
        try:
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            results = self.easy_reader.readtext(rgb, detail=1)
            if not results:
                return "", 0.0, []
            texts = [r[1] for r in results]
            confs = [float(r[2]) for r in results]
            joined = " ".join(texts)
            avg_conf = float(np.mean(confs)) if confs else 0.0
            return joined, avg_conf, confs
        except Exception as e:
            logger.debug(f"EasyOCR error: {e}")
            return "", 0.0, []

    def _hybrid_ocr_with_conf(self, img_bgr: np.ndarray) -> Tuple[str, float, List[float], str]:
        """Perform OCR using hybrid approach - try primary OCR first, fallback to secondary"""
        primary_text, primary_conf, primary_confs = "", 0.0, []
        fallback_text, fallback_conf, fallback_confs = "", 0.0, []
        
        # Try primary OCR first - Plate Recognizer
        if self.primary_ocr == "plate_recognizer" and self.plate_recognizer_available:
            primary_text, primary_conf, primary_confs = self._plate_recognizer_ocr_with_conf(img_bgr)
            if primary_conf > 0.5:  # Good enough confidence
                return primary_text, primary_conf, primary_confs, "plate_recognizer"
        
        # Try EasyOCR as primary if specified
        elif self.primary_ocr == "easyocr" and self.easy_reader is not None:
            primary_text, primary_conf, primary_confs = self._easy_ocr_with_conf(img_bgr)
            if primary_conf > 0.5:
                return primary_text, primary_conf, primary_confs, "easyocr"
        
        # If primary failed or low confidence, try fallback
        if self.use_ocr_fallback:
            fallback_engines = []
            
            # Add EasyOCR to fallback if it's not the primary
            if self.primary_ocr != "easyocr" and self.easy_reader is not None:
                fallback_engines.append(("easyocr", self._easy_ocr_with_conf))
            
            # Add Plate Recognizer to fallback if it's not the primary
            if self.primary_ocr != "plate_recognizer" and self.plate_recognizer_available:
                fallback_engines.append(("plate_recognizer", self._plate_recognizer_ocr_with_conf))
            
            # Try fallbacks and pick the best one
            for engine_name, engine_func in fallback_engines:
                fb_text, fb_conf, fb_confs = engine_func(img_bgr)
                if fb_conf > fallback_conf:
                    fallback_text = fb_text
                    fallback_conf = fb_conf
                    fallback_confs = fb_confs
                    if fb_conf > primary_conf:
                        return fallback_text, fallback_conf, fallback_confs, f"{engine_name}_fallback"
        
        # Return the best available result
        if primary_conf >= fallback_conf and primary_conf > 0:
            return primary_text, primary_conf, primary_confs, self.primary_ocr
        elif fallback_conf > 0:
            return fallback_text, fallback_conf, fallback_confs, "fallback"
        else:
            return "", 0.0, [], "none"

    def _ocr_with_conf(self, img_bgr: np.ndarray) -> Tuple[str, float, List[float], str]:
        """Main OCR method that uses hybrid approach"""
        return self._hybrid_ocr_with_conf(img_bgr)

    def _pattern_score(self, s: str) -> float:
        """Score text based on license plate pattern matching"""
        if not s:
            return 0.0
        for p in _PLATE_PATTERNS:
            if p.match(s):
                return 1.0
        if len(s) >= 6 and any(c.isalpha() for c in s) and any(c.isdigit() for c in s):
            return 0.5
        return 0.0

    def _postprocess_text(self, s: str) -> str:
        """Postprocess OCR text to improve accuracy"""
        if not s:
            return s
        t = re.sub(r'[^A-Z0-9]', '', s.upper())
        if not t:
            return t
        def fix_letters(x: str) -> str:
            return x.replace('0', 'O').replace('1', 'I').replace('8', 'B').replace('5', 'S')
        def fix_digits(x: str) -> str:
            return x.replace('O', '0').replace('I', '1').replace('B', '8').replace('S', '5')
        candidates = {t, fix_letters(t), fix_digits(t)}
        best = max(candidates, key=lambda x: self._pattern_score(x))
        return best

    def _extract_plate_high_quality(self, original_img: np.ndarray, bbox: List[int]) -> np.ndarray:
        """Extract license plate ROI with MINIMAL processing - NO automatic zooming"""
        x1, y1, x2, y2 = bbox
        h, w = original_img.shape[:2]
        
        # MINIMAL padding - MAX 2 pixels
        pad_pixels = min(2, int(min(x2-x1, y2-y1) * 0.01))
        x1p = max(0, x1 - pad_pixels)
        y1p = max(0, y1 - pad_pixels)
        x2p = min(w-1, x2 + pad_pixels)
        y2p = min(h-1, y2 + pad_pixels)
        
        # Extract ROI - NO automatic zooming/scaling
        roi = original_img[y1p:y2p, x1p:x2p]
        
        # Only apply zoom if user explicitly enabled it
        if self.auto_zoom:
            roi_h, roi_w = roi.shape[:2]
            min_reasonable_size = 50
            
            if roi_w < min_reasonable_size or roi_h < min_reasonable_size:
                scale_w = min_reasonable_size / roi_w if roi_w < min_reasonable_size else 1.0
                scale_h = min_reasonable_size / roi_h if roi_h < min_reasonable_size else 1.0
                scale = min(max(scale_w, scale_h), 2.0)  # Cap at 2x
                
                new_w = int(roi_w * scale)
                new_h = int(roi_h * scale)
                
                if scale > 1.0:
                    roi = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                else:
                    roi = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        return roi

    def _rectify_plate_quality(self, roi: np.ndarray) -> np.ndarray:
        """Rectify plate ONLY if user explicitly enabled auto_rectify"""
        # If auto_rectify is disabled, return the ROI as-is
        if not self.auto_rectify:
            return roi
        
        # Only proceed with rectification if user enabled it
        h, w = roi.shape[:2]
        
        # Use reasonable fixed size for rectified output
        target_height = 100
        aspect_ratio = 3.0
        target_width = int(target_height * aspect_ratio)
        
        try:
            if self.rectify_mode == "hough":
                return self._rectify_plate_hough(roi, target_width, target_height)
            elif self.rectify_mode == "contour":
                return self._rectify_plate_contour(roi, target_width, target_height)
            else:
                # If rectify_mode is "none" or unknown, return original
                return roi
        except Exception:
            # If rectification fails, return original
            return roi

    def _needs_enhancement(self, img: np.ndarray) -> bool:
        """Check if image needs enhancement for OCR"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Check contrast (standard deviation of pixel values)
        contrast = np.std(gray)
        if contrast < 25:
            return True
        
        # Check brightness
        brightness = np.mean(gray)
        if brightness < 50 or brightness > 200:
            return True
        
        return False

    def _adaptive_canny(self, gray: np.ndarray) -> np.ndarray:
        """Adaptive Canny edge detection using Otsu's method"""
        median = np.median(gray)
        sigma = 0.33
        lower = int(max(0, (1.0 - sigma) * median))
        upper = int(min(255, (1.0 + sigma) * median))
        if upper - lower < 30:
            lower = max(0, lower - 15)
            upper = min(255, upper + 15)
        return cv2.Canny(gray, lower, upper)

    def _rectify_plate_contour(self, roi: np.ndarray, out_w: int = 300, out_h: int = 100) -> np.ndarray:
        """Rectify plate using contour detection - only used if auto_rectify is enabled"""
        try:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur = cv2.bilateralFilter(gray, 5, 50, 50)
            edges = self._adaptive_canny(blur)
            
            cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return cv2.resize(roi, (out_w, out_h))
            c = max(cnts, key=cv2.contourArea)
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect).astype(np.float32)
            s = box.sum(axis=1)
            diff = np.diff(box, axis=1).flatten()
            tl = box[np.argmin(s)]
            br = box[np.argmax(s)]
            tr = box[np.argmin(diff)]
            bl = box[np.argmax(diff)]
            src = np.array([tl, tr, br, bl], dtype=np.float32)
            dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(roi, M, (out_w, out_h))
            return warped
        except Exception:
            try:
                return cv2.resize(roi, (out_w, out_h))
            except Exception:
                return roi

    def _rectify_plate_hough(self, roi: np.ndarray, out_w: int = 300, out_h: int = 100) -> np.ndarray:
        """Rectify plate using Hough line detection - only used if auto_rectify is enabled"""
        try:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur = cv2.bilateralFilter(gray, 5, 50, 50)
            edges = self._adaptive_canny(blur)
            lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=60, 
                                  minLineLength=int(min(roi.shape[:2]) * 0.4), maxLineGap=10)
            if lines is None or len(lines) < 2:
                return self._rectify_plate_contour(roi, out_w, out_h)
            
            def line_angle(l):
                x1,y1,x2,y2 = l
                return np.degrees(np.arctan2((y2-y1),(x2-x1)+1e-6))
            
            segments = [l[0] for l in lines]
            angles = np.array([line_angle(s) for s in segments])
            angles = ((angles + 90) % 180) - 90
            
            horiz_idx = np.where(np.abs(angles) < 20)[0]
            vert_idx = np.where(np.abs(angles) >= 20)[0]
            
            if len(horiz_idx) < 2 or len(vert_idx) < 2:
                return self._rectify_plate_contour(roi, out_w, out_h)

            def pick_top_two(seg_idx):
                candidates = [segments[i] for i in seg_idx]
                candidates = sorted(candidates, key=lambda s: np.hypot(s[2]-s[0], s[3]-s[1]), reverse=True)
                return candidates[:2]

            h_lines = pick_top_two(horiz_idx)
            v_lines = pick_top_two(vert_idx)
            
            if len(h_lines) < 2 or len(v_lines) < 2:
                return self._rectify_plate_contour(roi, out_w, out_h)

            def to_abcd(x1,y1,x2,y2):
                a = y1 - y2
                b = x2 - x1
                c = x1*y2 - x2*y1
                return a, b, c
            
            def intersect(l1, l2):
                a1,b1,c1 = to_abcd(*l1)
                a2,b2,c2 = to_abcd(*l2)
                det = a1*b2 - a2*b1
                if abs(det) < 1e-6:
                    return None
                x = (b1*c2 - b2*c1) / det
                y = (c1*a2 - c2*a1) / det
                return np.array([x,y], dtype=np.float32)

            pts = []
            for hl in h_lines:
                for vl in v_lines:
                    pt = intersect(hl, vl)
                    if pt is not None:
                        pts.append(pt)
            if len(pts) < 4:
                return self._rectify_plate_contour(roi, out_w, out_h)

            pts = np.array(pts)
            s = pts.sum(axis=1)
            diff = np.diff(pts, axis=1).flatten()
            tl = pts[np.argmin(s)]
            br = pts[np.argmax(s)]
            tr = pts[np.argmin(diff)]
            bl = pts[np.argmax(diff)]
            src = np.array([tl, tr, br, bl], dtype=np.float32)

            def dist(a,b): 
                return float(np.hypot(a[0]-b[0], a[1]-b[1]))
            
            w1 = dist(tl, tr)
            w2 = dist(bl, br)
            h1 = dist(tl, bl)
            h2 = dist(tr, br)
            
            if min(w1, w2) < 10 or min(h1, h2) < 10:
                return self._rectify_plate_contour(roi, out_w, out_h)
            
            aspect = max((w1+w2)/2.0, 1.0) / max((h1+h2)/2.0, 1.0)
            if aspect < 1.5 or aspect > 10.0:
                return self._rectify_plate_contour(roi, out_w, out_h)

            dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(roi, M, (out_w, out_h))
            return warped
        except Exception:
            return self._rectify_plate_contour(roi, out_w, out_h)

    def _run_detector(self, img: np.ndarray, imgsz: int) -> List[Dict]:
        """Run YOLO detector on image"""
        try:
            results = self.detector(img, conf=self.conf, imgsz=imgsz, augment=self.enable_tta)
        except Exception as e:
            logger.error(f"Detector failed: {e}")
            return []
        if not results:
            return []
        boxes = getattr(results[0], 'boxes', None)
        if boxes is None or len(boxes) == 0:
            return []
        out = []
        for b in boxes:
            try:
                conf_val = float(b.conf[0]) if hasattr(b.conf, '_len_') else float(b.conf)
                xyxy = b.xyxy[0].detach().cpu().numpy() if hasattr(b.xyxy, 'detach') else np.array(b.xyxy[0])
                out.append({"xyxy": xyxy, "conf": conf_val})
            except Exception:
                continue
        return out

    def _boxes_to_arrays(self, dets: List[Dict], img_w: int, img_h: int):
        """Convert detection boxes to normalized arrays"""
        if not dets:
            return [], [], []
        boxes_norm = []
        scores = []
        labels = []
        for d in dets:
            x1,y1,x2,y2 = d["xyxy"]
            boxes_norm.append([x1/img_w, y1/img_h, x2/img_w, y2/img_h])
            scores.append(float(d["conf"]))
            labels.append(0)
        return [boxes_norm], [scores], [labels]

    def _arrays_to_boxes(self, boxes_norm, scores, img_w, img_h):
        """Convert normalized arrays back to detection boxes"""
        fused = []
        for b, s in zip(boxes_norm, scores):
            x1 = max(0, min(img_w-1, int(b[0]*img_w)))
            y1 = max(0, min(img_h-1, int(b[1]*img_h)))
            x2 = max(0, min(img_w-1, int(b[2]*img_w)))
            y2 = max(0, min(img_h-1, int(b[3]*img_h)))
            fused.append({"xyxy": np.array([x1,y1,x2,y2], dtype=np.float32), "conf": float(s)})
        return fused

    def _fuse_detections(self, dets_a: List[Dict], dets_b: List[Dict], img_w: int, img_h: int) -> List[Dict]:
        """Fuse detections from multiple passes"""
        if not dets_a and not dets_b:
            return []
        if self.use_wbf and _HAS_WBF:
            a_boxes, a_scores, a_labels = self._boxes_to_arrays(dets_a, img_w, img_h)
            b_boxes, b_scores, b_labels = self._boxes_to_arrays(dets_b, img_w, img_h)
            boxes_list = a_boxes + b_boxes
            scores_list = a_scores + b_scores
            labels_list = a_labels + b_labels
            fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
                boxes_list, scores_list, labels_list,
                weights=None, iou_thr=0.55, skip_box_thr=self.conf
            )
            return self._arrays_to_boxes(fused_boxes, fused_scores, img_w, img_h)
        
        # Fallback simple NMS merge
        merged = dets_a + dets_b
        if not merged:
            return []
        boxes = np.array([m["xyxy"] for m in merged], dtype=np.float32)
        scores = np.array([m["conf"] for m in merged], dtype=np.float32)
        idxs = cv2.dnn.NMSBoxes(
            bboxes=[(int(b[0]), int(b[1]), int(b[2]-b[0]), int(b[3]-b[1])) for b in boxes],
            scores=scores.tolist(),
            score_threshold=self.conf,
            nms_threshold=0.55
        )
        fused = []
        if len(idxs) > 0:
            for i in (idxs.flatten() if hasattr(idxs, 'flatten') else idxs):
                fused.append({"xyxy": boxes[i], "conf": float(scores[i])})
        return fused

    def _stabilize_bbox(self, current_bbox, max_history=5):
        """Simple smoothing for video frames to reduce shakiness"""
        if not self._previous_bboxes:
            self._previous_bboxes.append(current_bbox)
            return current_bbox
        
        # Weight recent bboxes more heavily
        weights = [0.1, 0.15, 0.25, 0.3, 0.2]  # Sums to 1.0
        history = list(self._previous_bboxes)[-max_history:]
        
        smoothed = [0, 0, 0, 0]
        for i in range(4):  # x1, y1, x2, y2
            for j, bbox in enumerate(history):
                weight_idx = min(j, len(weights)-1)
                smoothed[i] += bbox[i] * weights[weight_idx]
            # Blend with current (70% current, 30% history) for stability
            smoothed[i] = 0.7 * current_bbox[i] + 0.3 * smoothed[i]
        
        self._previous_bboxes.append(current_bbox)
        return [int(coord) for coord in smoothed]

    def _detect_and_process(
        self,
        detection_img: np.ndarray,
        original_img: np.ndarray,
        run_id: str,
        variant_name: str,
    ) -> List[Dict]:
        """Detect and process license plates with USER-CONTROLLED processing"""
        h, w = original_img.shape[:2]
        
        # Primary detection pass
        dets_primary = self._run_detector(detection_img, imgsz=self.imgsz)
        
        # Dual-pass if needed (disabled by default for stability)
        dets_final = dets_primary
        if self.dual_pass:
            tiny_thresh = max(12, int(min(h, w) * self.dual_pass_threshold))
            too_few = len(dets_primary) == 0
            too_tiny = any(((d["xyxy"][2]-d["xyxy"][0]) < tiny_thresh or 
                          (d["xyxy"][3]-d["xyxy"][1]) < tiny_thresh) for d in dets_primary)
            if too_few or too_tiny:
                big_imgsz = int(self.imgsz * 1.33)
                dets_secondary = self._run_detector(detection_img, imgsz=big_imgsz)
                dets_final = self._fuse_detections(dets_primary, dets_secondary, w, h)
        
        plates: List[Dict] = []
        for i, d in enumerate(dets_final):
            try:
                conf_val = float(d["conf"])
                if conf_val < self.conf:
                    continue
                    
                x1, y1, x2, y2 = map(int, d["xyxy"])
                x1, y1, x2, y2 = clamp_bbox(x1, y1, x2, y2, w, h)
                if x2 <= x1 or y2 <= y1:
                    continue
                    
                # Use RAW bbox coordinates - NO aggressive padding
                # Extract ROI with user-controlled processing
                roi = self._extract_plate_high_quality(original_img, [x1, y1, x2, y2])
                if roi.size == 0:
                    continue
                
                # Apply rectification ONLY if user explicitly enabled it
                roi_rect = self._rectify_plate_quality(roi)
                
                # HIGH-QUALITY OCR WITH PLATE RECOGNIZER
                ocr_text, ocr_conf, ocr_variant = self._ocr_high_quality(roi_rect)
                processed_text = self._postprocess_text(ocr_text)
                
                plate = {
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],  # Use original bbox
                    'confidence': float(conf_val),
                    'text': processed_text,
                    'ocr_conf': float(ocr_conf),
                    'det_variant': variant_name,
                    'ocr_variant': ocr_variant,
                    'use_rectified': self.auto_rectify,  # Reflect user choice
                }
                plates.append(plate)
                
                # Save the extracted plate ROI
                try:
                    cv2.imwrite(
                        str(self.session_dir / f"{run_id}plate{variant_name}_{i}.jpg"),
                        roi_rect,  # This will be either original or rectified based on user choice
                        [cv2.IMWRITE_JPEG_QUALITY, 95]
                    )
                except Exception as e:
                    logger.debug(f"Failed to save plate preview: {e}")
                    
            except Exception as e:
                logger.debug(f"Plate processing failed: {e}")
                continue
        return plates

    def _score_plate_set(self, plates: Optional[List[Dict]]) -> float:
        """Score plate detection results"""
        if not plates:
            return 0.0
        det_confs = [p.get('confidence', 0.0) for p in plates]
        return float(np.mean(det_confs))

    def _ocr_high_quality(self, roi_rect: np.ndarray) -> Tuple[str, float, str]:
        """Enhanced OCR with Plate Recognizer integration"""
        if hasattr(self, 'manual_rotation_angle') and abs(self.manual_rotation_angle) > 0.01:
            roi_rect = crop_black_border(rotate_bound(roi_rect, self.manual_rotation_angle))

        
        candidates: List[Tuple[str, np.ndarray]] = [("original", roi_rect)]
        
        # Only create variants if image is poor quality
        if self._needs_enhancement(roi_rect):
            try:
                gray = cv2.cvtColor(roi_rect, cv2.COLOR_BGR2GRAY)
                
                # CLAHE for contrast (preserves quality)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                enhanced = clahe.apply(gray)
                candidates.append(("clahe", cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)))
                
                # Mild unsharp masking
                blurred = cv2.GaussianBlur(roi_rect, (0, 0), 1.0)
                sharpened = cv2.addWeighted(roi_rect, 1.5, blurred, -0.5, 0)
                candidates.append(("sharpened", sharpened))
                
            except Exception:
                pass
        
        # Try higher quality scales for better OCR results
        scales = [1.0, 1.5, 2.0]
        
        best_text, best_score, best_conf, best_tag, best_engine = "", -1.0, 0.0, "original", "none"
        
        for name, canvas in candidates:
            for s in scales:
                try:
                    if s != 1.0:
                        resized = cv2.resize(canvas, None, fx=s, fy=s, 
                                           interpolation=cv2.INTER_LANCZOS4)
                    else:
                        resized = canvas
                    
                    # Use hybrid OCR approach with Plate Recognizer
                    text, avg_conf, confs, engine_used = self._ocr_with_conf(resized)
                    proc = re.sub(r'[^A-Z0-9]', '', text.upper())
                    patt = self._pattern_score(proc)
                    
                    # Penalize excessive scaling in scoring
                    scale_penalty = 0.1 * abs(s - 1.0)
                    score = avg_conf + 0.35 * patt + 0.02 * len(proc) - scale_penalty
                    
                    if score > best_score:
                        best_score = score
                        best_text = proc
                        best_conf = avg_conf
                        best_tag = f"{name}_x{s:.1f}"
                        best_engine = engine_used
                except Exception:
                    continue
        
        return best_text, best_conf, f"{best_tag}_{best_engine}"

    def process_frame(self, frame: np.ndarray, tag: str = "frame") -> Optional[List[Dict]]:
        """Process a single frame with Plate Recognizer integration"""
        run_id = f"{tag}_{int(time.time()*1000) % 1_000_000}"
        
        try:
            cv2.imwrite(str(self.session_dir / f"{run_id}_0_original.jpg"), frame)
        except Exception:
            pass

        variants = self._global_variants(frame) if self.enable_preprocessing else [("orig", frame)]
        best_score = -1.0
        best_result: Optional[List[Dict]] = None
        best_variant_img = None
        best_variant_name = "orig"

        for name, imgv in variants:
            plates = self._detect_and_process(imgv, frame, run_id=run_id, variant_name=name)
            score = self._score_plate_set(plates)
            if plates and score > best_score:
                best_score = score
                best_result = plates
                best_variant_img = imgv
                best_variant_name = name

        if best_result:
            self._save_results(frame, best_variant_img, best_result, run_id=run_id, variant_name=best_variant_name)
            return best_result

        # Fallback on original single pass
        fallback = self._detect_and_process(frame, frame, run_id=run_id, variant_name='orig')
        if fallback:
            self._save_results(frame, frame, fallback, run_id=run_id, variant_name='orig')
            return fallback
        return None

    def _save_results(self, orig_img: np.ndarray, processed_img: Optional[np.ndarray], plates_data: List[Dict], run_id: str = '', variant_name: str = '') -> None:
        """Save processing results to files"""
        try:
            annotated = orig_img.copy()
            for plate in plates_data:
                x1, y1, x2, y2 = plate['bbox']
                # Draw GREEN bounding box around detected license plate
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                text = plate.get('text', '')
                if text:
                    cv2.putText(annotated, text, (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            name_prefix = f"{run_id}{variant_name}" if run_id else f"{uuid.uuid4().hex[:6]}{variant_name}"
            out_annot = self.session_dir / f"{name_prefix}_annotated.jpg"
            cv2.imwrite(str(out_annot), annotated)
            if processed_img is not None:
                out_proc = self.session_dir / f"{name_prefix}_processed.jpg"
                cv2.imwrite(str(out_proc), processed_img)

            out_txt = self.session_dir / f"{name_prefix}_results.txt"
            with open(out_txt, 'w', encoding='utf-8') as f:
                for i, plate in enumerate(plates_data, 1):
                    f.write(f"Plate {i}:\n")
                    f.write(f"- Coordinates: {plate['bbox']}\n")
                    f.write(f"- Detector conf: {plate['confidence']:.4f}\n")
                    f.write(f"- OCR Text: {plate.get('text', 'N/A')}\n")
                    f.write(f"- OCR Confidence: {plate.get('ocr_conf', 0.0):.4f}\n")
                    f.write(f"- Detection variant: {plate.get('det_variant')}\n")
                    f.write(f"- OCR variant: {plate.get('ocr_variant')}\n")
                    f.write(f"- Auto-rectify enabled: {self.auto_rectify}\n")
                    f.write(f"- Auto-zoom enabled: {self.auto_zoom}\n\n")
            logger.info(f"Saved results to {self.session_dir} ({name_prefix})")
        except Exception as e:
            logger.error(f"Failed to save results: {e}")

    def _track_vote_text(self, track: Dict) -> str:
        """Vote for best text in tracking history"""
        counts = defaultdict(float)
        for txt, c in zip(track['texts'], track['confs']):
            counts[txt] += max(0.01, float(c))
        if not counts:
            return ""
        return max(counts.items(), key=lambda x: x[1])[0]

    def _init_bytetrack(self):
        """Initialize ByteTrack tracker"""
        if self._tracker_state is None:
            self._tracker_state = {"initialized": True}

    def _apply_tracker(self, detections: List[Dict], frame_idx: int) -> List[Dict]:
        """Apply tracking to detections"""
        if self.tracker_type == "bytetrack":
            if self._tracker_state is None:
                self._init_bytetrack()
            return detections
        return detections

    def process_video(self, video_path: Union[str, Path], output_path: Optional[Union[str, Path]] = None, save_every_n: int = 2):
        """Process video file with license plate detection and OCR"""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        writer = None
        if output_path:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

        tracks = {}
        next_tid = 0
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            plates = self.process_frame(frame, tag=f"vidf{frame_idx}") or []
            plates = self._apply_tracker(plates, frame_idx)

            annotated = frame.copy()
            if self.tracker_type == "none":
                # Just draw detections with GREEN bounding boxes
                for p in plates:
                    x1,y1,x2,y2 = p['bbox']
                    text = p.get('text', '')
                    cv2.rectangle(annotated, (x1,y1),(x2,y2),(0,255,0),2)
                    if text:
                        cv2.putText(annotated, text, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            elif self.tracker_type == "iou":
                # IOU-based tracking
                matched = set()
                for p in plates:
                    best_tid = None
                    best_i = 0.0
                    for tid, t in tracks.items():
                        i = iou(p['bbox'], t['bbox'])
                        if i > best_i:
                            best_i = i
                            best_tid = tid
                    if best_i >= self.track_iou_thresh and best_tid is not None:
                        t = tracks[best_tid]
                        t['bbox'] = p['bbox']
                        t['texts'].append(p.get('text',""))
                        t['confs'].append(p.get('ocr_conf', 0.0))
                        t['last_seen'] = frame_idx
                        matched.add(best_tid)
                        x1,y1,x2,y2 = p['bbox']
                        text = self._track_vote_text(t)
                        cv2.rectangle(annotated, (x1,y1),(x2,y2),(255,200,0),2)
                        if text:
                            cv2.putText(annotated, text, (x1, y1-10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
                    else:
                        tid = next_tid
                        next_tid += 1
                        tracks[tid] = {
                            'bbox': p['bbox'],
                            'texts': deque([p.get('text',"")], maxlen=self.track_history),
                            'confs': deque([p.get('ocr_conf', 0.0)], maxlen=self.track_history),
                            'last_seen': frame_idx,
                        }
                        x1,y1,x2,y2 = p['bbox']
                        text = p.get('text', '')
                        cv2.rectangle(annotated, (x1,y1),(x2,y2),(0,255,255),2)
                        if text:
                            cv2.putText(annotated, text, (x1, y1-10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                # Remove stale tracks
                stale = [tid for tid,t in tracks.items() if frame_idx - t['last_seen'] > self.track_history*2]
                for tid in stale:
                    del tracks[tid]
            else:
                # ByteTrack path (placeholder)
                for p in plates:
                    x1,y1,x2,y2 = p['bbox']
                    text = p.get('text', '')
                    cv2.rectangle(annotated, (x1,y1),(x2,y2),(0,255,0),2)
                    if text:
                        cv2.putText(annotated, text, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if writer is not None:
                writer.write(annotated)

            if frame_idx % save_every_n == 0:
                cv2.imwrite(str(self.session_dir / f"video_frame_{frame_idx:06d}_annot.jpg"), annotated)

            frame_idx += 1

        cap.release()
        if writer is not None:
            writer.release()
        logger.info(f"Finished video. Frames processed: {frame_idx}")

def parse_args():
    p = argparse.ArgumentParser(description='Enhanced License Plate Pipeline with Plate Recognizer')
    p.add_argument('--image', type=str, help='Path to input image')
    p.add_argument('--video', type=str, help='Path to input video')
    p.add_argument('--batch', type=str, help='Path to folder with images')
    p.add_argument('--output', type=str, help='Output video path')
    p.add_argument('--rotation-angle', type=float, default=0.0, help='Manually rotate plate ROI before OCR')


    p.add_argument('--detector', type=str, default='models/detection/best1.pt', 
                   help='Path to YOLO model weights')
    p.add_argument('--results', type=str, default='pipeline_results')
    p.add_argument('--conf', type=float, default=0.45)
    p.add_argument('--imgsz', type=int, default=960)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--no-preprocess', action='store_true')
    p.add_argument('--no-tta', action='store_true')
    p.add_argument('--no-half', action='store_true')

    # OCR arguments
    p.add_argument('--primary-ocr', type=str, default='plate_recognizer', 
                   choices=['plate_recognizer', 'easyocr'], 
                   help='Primary OCR engine (default: plate_recognizer)')
    p.add_argument('--no-ocr-fallback', action='store_true', help='Disable OCR fallback mechanism')
    
    # Plate Recognizer arguments
    p.add_argument('--plate-recognizer-api-key', type=str, default=None,
                   help='API key for Plate Recognizer (or set PLATE_RECOGNIZER_API_KEY env var)')
    p.add_argument('--plate-recognizer-regions', type=str, nargs='+', default=None,
                   help='Regions for Plate Recognizer (e.g., us-ca mx)')
    
    # NEW: User control arguments
    p.add_argument('--auto-rectify', action='store_true', help='Enable automatic rectification (perspective correction)')
    p.add_argument('--auto-zoom', action='store_true', help='Enable automatic zooming/scaling')
    p.add_argument('--rectify-mode', type=str, default='contour', choices=['none', 'contour', 'hough'],
                   help='Rectification method if auto-rectify is enabled')
    
    return p.parse_args()

def main():
    args = parse_args()
    
    # Get API key from environment if not provided
    plate_recognizer_api_key = (args.plate_recognizer_api_key or 
                               os.getenv('PLATE_RECOGNIZER_API_KEY') or
                               'c328c9081293627b72fdb80787c870e79e2c9f2f')
    
    pipeline = BestLicensePlatePipeline(
        detector_path=args.detector,
        use_gpu=not args.cpu,
        conf=args.conf,
        imgsz=args.imgsz,
        results_root=args.results,
        enable_preprocessing=not args.no_preprocess,
        enable_tta=not args.no_tta,
        half_precision=not args.no_half,
        primary_ocr=args.primary_ocr,
        use_ocr_fallback=not args.no_ocr_fallback,
        plate_recognizer_api_key=plate_recognizer_api_key,
        plate_recognizer_regions=args.plate_recognizer_regions,
        
        # STABILITY-FOCUSED PARAMETERS
        dual_pass=False,           # Disabled for stability
        use_wbf=False,            # Disabled for stability  
        
        # NEW: User control parameters
        auto_rectify=args.auto_rectify,  # User control for rectification
        auto_zoom=args.auto_zoom,        # User control for zooming
        rectify_mode=args.rectify_mode,
        manual_rotation_angle=args.rotation_angle,  # User choice of rectification method
    )

    if args.image:
        img = pipeline._load_image(args.image)
        if img is not None:
            res = pipeline.process_frame(img, tag="image")
            print('Detection Results:', res)
        else:
            print(f"Failed to load image: {args.image}")
    elif args.video:
        pipeline.process_video(args.video, args.output)
    elif args.batch:
        results = {}
        exts = ['.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff']
        for p in Path(args.batch).glob('*'):
            if p.suffix.lower() in exts:
                img = pipeline._load_image(p)
                if img is not None:
                    r = pipeline.process_frame(img, tag=p.stem)
                    if r:
                        results[str(p)] = r
        print(f'Batch complete: {len(results)} images with detections')
    else:
        print('Provide --image, --video or --batch')

if __name__ == '__main__':
    main()