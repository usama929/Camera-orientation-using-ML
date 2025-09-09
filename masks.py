import torch
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision import transforms
from PIL import Image
import os

# Load a pre-trained DeepLabV3 model
model = deeplabv3_resnet50(pretrained=True)
model.eval()

# Function to create a segmentation mask
def create_segmentation_mask(image_path, output_path):
    # Read the image
    image = Image.open(image_path).convert("RGB")
    
    # Define the standard transform to be applied to the image
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Apply the transform and add a batch dimension
    input_tensor = transform(image).unsqueeze(0)
    
    # Perform inference
    with torch.no_grad():
        output = model(input_tensor)['out'][0]
    
    # The output has shape (num_classes, H, W), and we take the argmax to get the most likely class for each pixel
    output_predictions = output.argmax(0)
    
    # Convert to a PIL image and save to disk
    output_image = Image.fromarray(output_predictions.byte().cpu().numpy())
    output_image.save(output_path)

frames_directory = 'frames'

# Directory where you want to save the segmentation masks
masks_directory = 'masks'
if not os.path.exists(masks_directory):
    os.makedirs(masks_directory)

# Process each frame and create a segmentation mask
for frame_name in sorted(os.listdir(frames_directory)):
    frame_path = os.path.join(frames_directory, frame_name)
    mask_path = os.path.join(masks_directory, f"mask_{frame_name}")
    create_segmentation_mask(frame_path, mask_path)
    print(f"Created segmentation mask for {frame_name}")
