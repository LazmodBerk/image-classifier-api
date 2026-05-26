from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
import torch
import torchvision.transforms as transforms

app = FastAPI(title="Raccoon Detector API")

# Modeli CPU'da çalışacak şekilde yüklüyoruz (Docker içinde ve Mac ARM'da sorunsuz çalışması için)
# .pth dosyasının yolunu tam belirtiyoruz
model_path = 'app/raccoon_detector.pth'
model = torch.load(model_path, map_location=torch.device('cpu'))
model.eval() # Modeli tahmin (inference) moduna al

# Görüntüyü PyTorch modelinin beklediği Tensor formatına dönüştürme
def prepare_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    # DİKKAT: Buradaki Resize değeri Colab'da modeli eğitirken kullandığın değerle aynı olmalı
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        # Eğer Colab'da normalize işlemi yaptıysan, alttaki satırın yorumunu kaldır ve değerleri gir:
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    tensor_image = transform(image)
    # Modele tek bir görsel gönderdiğimiz için "Batch" boyutu (1, C, H, W) ekliyoruz
    tensor_image = tensor_image.unsqueeze(0) 
    return tensor_image

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    
    # Görüntüyü hazırla
    tensor_image = prepare_image(image_bytes)
    
    # Modelden tahmin al
    with torch.no_grad(): # Gradyan hesaplamalarını kapatarak performansı artır
        outputs = model(tensor_image)
        
        # En yüksek olasılıklı sınıfı bul
        _, predicted = torch.max(outputs, 1)
        predicted_class = predicted.item()
        
    # JSON formatında döndür
    return {
        "filename": file.filename,
        "prediction": str(predicted_class), 
        "model_type": "PyTorch (.pth)"
    }