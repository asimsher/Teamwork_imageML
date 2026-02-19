import torch
from fastapi import FastAPI
import uvicorn
import io
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import streamlit as st

classes = torch.load('classes_data.pth')


class All_Image_Pro(nn.Module):
  def __init__(self):
     super().__init__()
     self.first = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8, 8))
      )
     self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128 * 8 * 8, 256), # Corrected input size
        nn.ReLU(),
        nn.Linear(256, 26)
     )

  def forward(self, image):
    image = self.first(image)
    image = self.second(image)
    return image


device = torch.device( 'cuda' if torch.cuda.is_available() else 'cpu' )
model = All_Image_Pro()
model.load_state_dict( torch.load( 'model_pro_26 (1).pth', map_location=device ) )
model.to( device )
model.eval()


teamwork_app = FastAPI()


transform_a = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),

])

st.title('Teamwork_26_ProImg CLASSIFIER MODEL')
st.text('Загрузить изображение с цифрой, и модель попробует ее распознать')

teamwork_image = st.file_uploader('Выберите изображение', type=['png', 'jpg', 'jpeg', 'svg'])

if not teamwork_image:
    st.info('Загрузите изображение')
else:
    st.image(teamwork_image, caption='Загруженное изображение')

if st.button('Определите цифру'):
    try:
        data = teamwork_image.read()
        img = Image.open(io.BytesIO(data))
        img_tensor = transform_a(img).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(img_tensor)
            result = pred.argmax(dim=1).item()
        st.success(f'Модель думает, что это цифрa: {classes[result]}')

    except Exception as e:
        st.exception(f'Error {str(e)}')