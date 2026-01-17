"""
Backend FastAPI server cho AI Curtain Try-on
Chạy trên máy tính local hoặc Google Colab
"""

import torch
import cv2
import numpy as np
from PIL import Image, ImageFilter
from segment_anything import sam_model_registry, SamPredictor
from diffusers import StableDiffusionControlNetInpaintPipeline, ControlNetModel, UniPCMultistepScheduler
from transformers import pipeline
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from io import BytesIO
import nest_asyncio
import uvicorn

# ============================================
# CẤU HÌNH
# ============================================
SAM_CHECKPOINT = "sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print(f"🚀 Đang chạy trên thiết bị: {device}")

# ============================================
# LOAD MODELS (Chạy một lần khi khởi động)
# ============================================
print("⏳ Đang load SAM (vit_b)...")
sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(device=device)
sam_predictor = SamPredictor(sam)

print("⏳ Đang load Depth Estimator...")
depth_estimator = pipeline('depth-estimation', device=0 if device=="cuda" else -1)

print("⏳ Đang load Stable Diffusion & ControlNet Depth...")
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/control_v11f1p_sd15_depth",
    torch_dtype=dtype
)

pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
    "Uminosachi/realisticVisionV51_v51VAE-inpainting",
    controlnet=controlnet,
    torch_dtype=dtype,
    safety_checker=None
)

pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
pipe.enable_model_cpu_offload()

print("✅ --- HOÀN TẤT LOAD MODEL ---")

# ============================================
# HELPER FUNCTIONS
# ============================================

def get_depth_map(image):
    """
    Tạo bản đồ chiều sâu (Depth Map) thay vì Canny.
    Giúp AI hiểu không gian 3D của cửa sổ.
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    depth_result = depth_estimator(image)['depth']
    depth_result = np.array(depth_result)
    depth_result = depth_result[:, :, None]
    depth_result = np.concatenate([depth_result, depth_result, depth_result], axis=2)
    return Image.fromarray(depth_result)

def dilate_mask(mask_array, expansion_amount):
    if expansion_amount <= 0:
        return mask_array
    kernel_size = int(expansion_amount)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(mask_array, kernel, iterations=1)
    return dilated

def run_curtain_tryon_core(img_pil, prompt, neg_prompt, bbox, expansion, control_scale, process_res):
    """Core function xử lý try-on rèm."""
    image_pil = img_pil.convert("RGB")
    w_orig, h_orig = image_pil.size
    process_size = int(process_res)

    # Resize để xử lý
    image_resized = image_pil.resize((process_size, process_size), resample=Image.LANCZOS)

    # Tính bounding box
    if bbox is None:
        bbox_arr = np.array([0, 0, w_orig, h_orig])
    else:
        x_min, y_min, x_max, y_max = bbox
        x_min = max(0, min(w_orig - 1, x_min))
        x_max = max(1, min(w_orig, x_max))
        y_min = max(0, min(h_orig - 1, y_min))
        y_max = max(1, min(h_orig, y_max))
        bbox_arr = np.array([x_min, y_min, x_max, y_max])

    # Chạy SAM để lấy mask vùng cửa
    print(f"🎯 SAM bbox array: {bbox_arr}")
    sam_predictor.set_image(np.array(image_pil))
    masks, scores, _ = sam_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=bbox_arr[None, :],
        multimask_output=False,
    )
    print(f"🎭 SAM mask score: {scores[0] if len(scores) > 0 else 'N/A'}")
    sam_mask_uint8 = (masks[0] * 255).astype(np.uint8)
    
    # Debug: kiểm tra mask có đủ lớn không
    mask_area = np.sum(sam_mask_uint8 > 0)
    total_pixels = sam_mask_uint8.shape[0] * sam_mask_uint8.shape[1]
    mask_ratio = mask_area / total_pixels
    print(f"📊 Mask area: {mask_area}/{total_pixels} pixels ({mask_ratio*100:.2f}%)")

    # Resize mask theo kích thước xử lý
    mask_pil_temp = Image.fromarray(sam_mask_uint8).resize(
        (process_size, process_size), resample=Image.NEAREST
    )
    mask_np_temp = np.array(mask_pil_temp)

    # Nới rộng mask
    scaled_expansion = int(expansion * (process_size / 512))
    mask_dilated_np = dilate_mask(mask_np_temp, scaled_expansion)
    mask_pil = Image.fromarray(mask_dilated_np).convert("L")
    mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=5))

    # Làm mờ vùng rèm để inpaint mượt hơn
    blurred_image = image_resized.filter(ImageFilter.GaussianBlur(radius=30))
    image_for_inpaint_pil = Image.composite(blurred_image, image_resized, mask_pil)

    # Depth map cho ControlNet
    control_image = get_depth_map(image_resized)

    torch.cuda.empty_cache()

    output = pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        image=image_for_inpaint_pil,
        mask_image=mask_pil,
        control_image=control_image,
        num_inference_steps=30,
        guidance_scale=7.5,
        controlnet_conditioning_scale=control_scale,
    ).images[0]

    return output.resize((w_orig, h_orig), resample=Image.LANCZOS)

# ============================================
# FASTAPI APP
# ============================================

app = FastAPI(title="AI Curtain Try-on API")

# CORS middleware để frontend có thể gọi API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Production: chỉ định domain cụ thể
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Danh sách mẫu rèm
CURTAIN_TEMPLATES = [
    {
        "id": "white_solid",
        "name": "Rèm trắng trơn sang trọng",
        "thumbnail_url": "https://dummyimage.com/600x800/ffffff/000000&text=White+Curtain",
        "prompt": "A pair of white solid curtains, cotton, blackout, highly detailed fabric texture, interior design photography, realistic lighting, 8k, masterpiece, architectural digest style, sharp focus",
        "neg_prompt": "window frame distortion, messy, artifacts, bad anatomy, low quality, blurry, broken wall, ugly, text, watermark",
    },
    {
        "id": "beige_linen",
        "name": "Rèm vải linen màu beige",
        "thumbnail_url": "https://dummyimage.com/600x800/f5f5dc/000000&text=Beige+Linen",
        "prompt": "Beige linen curtains, soft natural fabric, light filtering, modern minimal interior, warm sunlight, realistic lighting, 8k, photography, detailed fabric folds",
        "neg_prompt": "cartoon, illustration, low quality, artifacts, watermark, text",
    },
    {
        "id": "dark_blackout",
        "name": "Rèm tối màu chắn sáng",
        "thumbnail_url": "https://dummyimage.com/600x800/333333/ffffff&text=Dark+Blackout",
        "prompt": "Dark grey blackout curtains, thick fabric, luxurious hotel room style, cinematic lighting, high detail, 8k, interior photography",
        "neg_prompt": "washed out colors, low quality, artifacts, watermark, text",
    },
]

@app.get("/")
async def root():
    return {"message": "AI Curtain Try-on API", "status": "running"}

@app.get("/curtains")
async def list_curtains():
    """Trả về danh sách các mẫu rèm cho mobile app hiển thị."""
    return CURTAIN_TEMPLATES

@app.post("/tryon")
async def tryon_curtain(
    image: UploadFile = File(..., description="Ảnh chụp cửa sổ"),
    template_id: str = Form(None, description="ID mẫu rèm được chọn"),
    prompt: str = Form(None, description="Prompt tuỳ chỉnh, nếu muốn override template"),
    neg_prompt: str = Form(None, description="Negative prompt tuỳ chỉnh"),
    x_min: int = Form(0, description="Toạ độ x góc trái trên của vùng cửa"),
    y_min: int = Form(0, description="Toạ độ y góc trái trên của vùng cửa"),
    x_max: int = Form(0, description="Toạ độ x góc phải dưới của vùng cửa"),
    y_max: int = Form(0, description="Toạ độ y góc phải dưới của vùng cửa"),
    expansion: int = Form(50, description="Độ nới rộng mask"),
    control_scale: float = Form(0.35, description="Độ bám ControlNet"),
    process_res: int = Form(768, description="Độ phân giải xử lý (512-1024)"),
):
    """Endpoint chính: nhận ảnh + vùng cửa + mẫu rèm, trả về ảnh try-on."""

    # Lấy template nếu có
    tpl = None
    if template_id is not None:
        for t in CURTAIN_TEMPLATES:
            if t["id"] == template_id:
                tpl = t
                break
        if tpl is None:
            return JSONResponse({"error": "Template not found"}, status_code=404)

    final_prompt = prompt or (tpl["prompt"] if tpl else "")
    final_neg_prompt = neg_prompt or (tpl["neg_prompt"] if tpl else "")

    if not final_prompt:
        return JSONResponse({"error": "Prompt is required"}, status_code=400)

    # Đọc ảnh
    img_bytes = await image.read()
    img_pil = Image.open(BytesIO(img_bytes)).convert("RGB")
    w_img, h_img = img_pil.size
    print(f"📸 Image size: {w_img}x{h_img}")
    print(f"📦 Received bbox: x_min={x_min}, y_min={y_min}, x_max={x_max}, y_max={y_max}")

    # Nếu bbox không hợp lệ thì cho full ảnh
    bbox = None
    if x_max > x_min and y_max > y_min:
        # Đảm bảo bbox nằm trong ảnh
        x_min_clamped = max(0, min(w_img - 1, x_min))
        y_min_clamped = max(0, min(h_img - 1, y_min))
        x_max_clamped = max(1, min(w_img, x_max))
        y_max_clamped = max(1, min(h_img, y_max))
        bbox = (x_min_clamped, y_min_clamped, x_max_clamped, y_max_clamped)
        print(f"✅ Using bbox: {bbox}")
    else:
        print(f"⚠️ Invalid bbox, using full image")

    try:
        result_pil = run_curtain_tryon_core(
            img_pil,
            final_prompt,
            final_neg_prompt,
            bbox,
            expansion,
            control_scale,
            process_res,
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)

    buf = BytesIO()
    result_pil.save(buf, format="PNG")
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png")

# ============================================
# CHẠY SERVER
# ============================================

if __name__ == "__main__":
    import sys
    
    # Kiểm tra xem có đang chạy trong Colab/Jupyter không
    is_colab = 'google.colab' in str(sys.modules) or 'ipykernel' in str(sys.modules)
    
    if is_colab:
        # Chạy trong Colab: dùng threading để tránh conflict với event loop
        import threading
        
        def run_server():
            """Chạy uvicorn server trong thread riêng với event loop mới"""
            # Tạo event loop mới trong thread này
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            config = uvicorn.Config(app, host="0.0.0.0", port=8000, log_level="info")
            server = uvicorn.Server(config)
            loop.run_until_complete(server.serve())
        
        print("✅ FastAPI server sẵn sàng (Colab mode)!")
        print("📡 Server đang chạy tại: http://localhost:8000")
        print("📚 API docs: http://localhost:8000/docs")
        print("\n💡 Để expose ra ngoài, chạy:")
        print("   !pip install pyngrok")
        print("   from pyngrok import ngrok")
        print("   public_url = ngrok.connect(8000)")
        print(f"   print(f'Backend URL: {{public_url}}')")
        
        # Chạy server trong background thread
        server_thread = threading.Thread(target=run_server, daemon=True)
        server_thread.start()
        
        # Giữ cell chạy
        import time
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n⏹️  Server đã dừng")
    else:
        # Chạy trên máy tính local: dùng uvicorn.run() bình thường
        nest_asyncio.apply()
        
        print("✅ FastAPI server sẵn sàng!")
        print("📡 Truy cập: http://localhost:8000")
        print("📚 API docs: http://localhost:8000/docs")
        
        uvicorn.run(app, host="0.0.0.0", port=8000)
