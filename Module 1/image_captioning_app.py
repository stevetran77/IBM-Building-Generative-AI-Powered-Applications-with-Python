import gradio as gr
import numpy as np
from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration

# Load the pretrained processor and model
processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

def caption_image(input_image):
    if input_image is None:
        return "Please take a photo or upload an image first."

    if isinstance(input_image, np.ndarray):
        raw_image = Image.fromarray(input_image).convert('RGB')
    elif isinstance(input_image, Image.Image):
        raw_image = input_image.convert('RGB')
    else:
        try:
            raw_image = Image.fromarray(np.array(input_image)).convert('RGB')
        except Exception:
            return "Unable to read the image. Please try taking the photo again."

    text = "the image of"
    inputs = processor(images=raw_image, text=text, return_tensors="pt")

    outputs = model.generate(**inputs, max_length=50)
    caption = processor.decode(outputs[0], skip_special_tokens=True)

    return caption

iface = gr.Interface(
    fn=caption_image,
    inputs=gr.Image(type="pil", sources=["webcam", "upload"]),
    outputs="text",
    title="Image Captioning",
    description="This is a simple web app for generating captions for images using a pre-trained model."
)

iface.launch()