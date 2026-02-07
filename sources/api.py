import cv2
import numpy as np
import uvicorn
import os
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form
from fastapi.responses import Response, JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from iopaint.model_manager import ModelManager
from iopaint.schema import InpaintRequest
import sys
import torch
from transformers import (
    Qwen2_5_VL_ForConditionalGeneration,
    AutoTokenizer,
    AutoProcessor,
)
from qwen_vl_utils import process_vision_info

api_key = os.environ.get("api_key")

app = FastAPI(title="IOPaint Service")


# API Key 鉴权中间件
class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    # 不需要鉴权的路径列表
    EXEMPT_PATHS = {"/", "/docs", "/openapi.json", "/redoc"}

    async def dispatch(self, request: Request, call_next):
        # 如果未配置 api_key，跳过鉴权
        if not api_key:
            return await call_next(request)

        # 健康检查等路径不需要鉴权
        if request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        # 从请求头获取 API Key
        # 支持两种方式：X-API-Key 或 Authorization: Bearer <token>
        request_api_key = request.headers.get("X-API-Key")
        if not request_api_key:
            auth_header = request.headers.get("Authorization")
            if auth_header and auth_header.startswith("Bearer "):
                request_api_key = auth_header[7:]  # 去掉 "Bearer " 前缀

        # 验证 API Key
        if not request_api_key:
            return JSONResponse(
                status_code=401,
                content={
                    "detail": "Missing API Key. Provide via 'X-API-Key' header or 'Authorization: Bearer <token>'"
                },
            )

        if request_api_key != api_key:
            return JSONResponse(status_code=403, content={"detail": "Invalid API Key"})

        return await call_next(request)


# 注册中间件
app.add_middleware(APIKeyAuthMiddleware)

# Global variables
VERSION = "1.1.4 (No Conv Again - Clean)"
model_manager = None
lama_model = None
vlm_model = None
vlm_processor = None


def get_model():
    """Lazy load Inpaint model"""
    global model_manager, lama_model
    if model_manager is None:
        print(f"Loading IOPaint ModelManager (Version: {VERSION})...")
        # Use CPU by default for Cloud Run unless GPU is configured
        device = "cuda" if os.environ.get("USE_GPU") == "true" else "cpu"
        model_manager = ModelManager(name="lama", device=device)
        lama_model = model_manager
    return lama_model


def get_vlm():
    """Lazy load Qwen2.5-VL-7B-Instruct model"""
    global vlm_model, vlm_processor
    if vlm_model is None:
        print(f"Loading Qwen2.5-VL-7B-Instruct...")
        try:
            # Use GPU if available
            use_gpu = os.environ.get("USE_GPU") == "true"
            device_map = "cuda" if use_gpu else "cpu"

            # Model ID
            # Use 3B-Instruct for lighter deployment if needed: "Qwen/Qwen2.5-VL-3B-Instruct"
            model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

            print(f"Loading model {model_id} to {device_map}...")

            # Load Processor
            vlm_processor = AutoProcessor.from_pretrained(
                model_id, trust_remote_code=True
            )

            # Load Model
            # We use float16 if on GPU for memory saving, else float32
            torch_dtype = torch.float16 if use_gpu else torch.float32

            quantization_config = None
            if use_gpu:
                from transformers import BitsAndBytesConfig

                quantization_config = BitsAndBytesConfig(load_in_4bit=True)

            vlm_model = Qwen2_5_VL_ForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                device_map="auto" if use_gpu else None,
                quantization_config=quantization_config,
                attn_implementation="flash_attention_2" if use_gpu else "eager",
                trust_remote_code=True,
            )
            vlm_model.eval()
            print("Qwen2.5-VL-7B-Instruct loaded successfully.")
        except Exception as e:
            print(f"Failed to load VLM model: {e}")
            raise e
    return vlm_model, vlm_processor


@app.on_event("startup")
async def startup_event():
    get_model()


@app.get("/")
def read_root():
    return {"status": "IOPaint Service Running", "model": "LaMa", "version": VERSION}


@app.post("/inpaint")
async def inpaint(image: UploadFile = File(...), mask: UploadFile = File(...)):
    """
    Upload an image and a mask.
    The mask should be a grayscale image where white (255) pixels indicate the area to inpaint.
    """
    try:
        # Read image content
        image_content = await image.read()
        image_nparr = np.frombuffer(image_content, np.uint8)
        img = cv2.imdecode(image_nparr, cv2.IMREAD_COLOR)

        # Read mask content
        mask_content = await mask.read()
        mask_nparr = np.frombuffer(mask_content, np.uint8)
        # Read as grayscale
        msk = cv2.imdecode(mask_nparr, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        if msk is None:
            raise HTTPException(status_code=400, detail="Invalid mask file")

        # Ensure mask shape matches image shape
        h, w = img.shape[:2]
        mh, mw = msk.shape[:2]

        if (h, w) != (mh, mw):
            print(f"Resizing mask from {(mh, mw)} to {(h, w)}")
            msk = cv2.resize(msk, (w, h), interpolation=cv2.INTER_NEAREST)

        # Inpaint
        print("Inpainting...")
        inpaint_model = get_model()

        # IOPaint expects RGB image
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Perform inpainting
        print(f"DEBUG: inpaint_model type: {type(inpaint_model)}")

        # Try calling it directly
        res_img_rgb = inpaint_model(img_rgb, msk, InpaintRequest())
        print(f"DEBUG: res_img_rgb shape: {res_img_rgb.shape}")

        # Convert back to BGR for encoding
        # Deduction: Model returns BGR.
        # 1.1.2 (With Conv) was Swapped. So With Conv -> RGB -> Swapped.
        # So No Conv -> BGR -> Correct.
        res_img = res_img_rgb

        # Return Result
        _, encoded_img = cv2.imencode(".jpg", res_img)
        return Response(content=encoded_img.tobytes(), media_type="image/jpeg")

    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/vlm")
async def vlm_chat(image: UploadFile = File(...), text: str = Form(...)):
    """
    Qwen2.5-VL Interface
    """
    from PIL import Image
    import io

    try:
        # Read image
        image_content = await image.read()
        pil_image = Image.open(io.BytesIO(image_content)).convert("RGB")

        # Load model
        model, processor = get_vlm()

        # Prepare messages
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": text},
                ],
            }
        ]

        # Preparation for inference
        text_input = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        # Move inputs to device
        inputs = inputs.to(model.device)

        # Inference
        print("Running VLM inference...")
        generated_ids = model.generate(**inputs, max_new_tokens=512)

        # Decode output
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return JSONResponse(content={"response": output_text})

    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
