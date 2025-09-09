import os
import torch
import numpy as np
from PIL import Image
from pytorch3d.renderer import (
    FoVPerspectiveCameras, RasterizationSettings, MeshRenderer,
    MeshRasterizer, SoftSilhouetteShader, BlendParams, look_at_view_transform
)
from pytorch3d.structures import Meshes
from pytorch3d.utils import ico_sphere

# Setup
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.set_device(device)

# Function to create a renderer
def create_renderer(image_size):
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(
            cameras=cameras, 
            raster_settings=RasterizationSettings(
                image_size=image_size,
                blur_radius=0.0,
                faces_per_pixel=1,
            )
        ),
        shader=SoftSilhouetteShader(blend_params=BlendParams(sigma=1e-4, gamma=1e-4))
    )
    return renderer

# Create a sphere mesh as a placeholder for the object
sphere_mesh = ico_sphere(level=3, device=device)
sphere_meshes = Meshes(verts=[sphere_mesh.verts_list()[0]], 
                       faces=[sphere_mesh.faces_list()[0]])

# Initialize the camera settings
R_init, T_init = look_at_view_transform(2.7, 0.0, 0.0, device=device)
cameras = FoVPerspectiveCameras(device=device, R=R_init, T=T_init)
image_size = 256  
renderer = create_renderer(image_size)

# Load frame and mask paths
frame_directory = "frames"
mask_directory = "masks"
frame_files = sorted(os.listdir(frame_directory))
mask_files = sorted(os.listdir(mask_directory))

# Functions to load an image and a mask
def load_image(path):
    with Image.open(path) as img:
        img = img.convert("RGB")
    return torch.from_numpy(np.array(img)).to(device).float() / 255.0

def load_mask(path):
    with Image.open(path) as img:
        mask = img.convert("L")
    return torch.from_numpy(np.array(mask)).to(device).float() / 255.0

# Optimization
num_views = len(frame_files)
num_iterations = 300 
optimizer = torch.optim.Adam(cameras.parameters(), lr=0.001)

# Store camera poses
camera_poses = []

for i in range(num_iterations):
    total_loss = 0.0
    for view_idx in range(num_views):
        # Load the current image and mask
        frame_path = os.path.join(frame_directory, frame_files[view_idx])
        mask_path = os.path.join(mask_directory, mask_files[view_idx])
        mask = load_mask(mask_path)[None, None, ...]
        
        # Render the silhouette from the current camera view
        silhouette = renderer(sphere_meshes, cameras=cameras, R=cameras.R, T=cameras.T)
        
        # Calculate the loss as the mean squared error
        loss = ((silhouette[..., 3] - mask) ** 2).mean()
        total_loss += loss

    # Backpropagation
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    # Print the loss every 10 iterations
    if i % 10 == 0:
        print(f"Iteration {i} of {num_iterations}, Total Loss: {total_loss.item()}")

    # Store the current camera poses after each iteration
    R, T = cameras.get_camera_center()
    camera_poses.append((R.cpu().detach().numpy(), T.cpu().detach().numpy()))

# Save final camera parameters and poses
final_R, final_T = cameras.get_camera_center()
print("Final camera rotation:", final_R)
print("Final camera translation:", final_T)

# Optionally, save the camera poses to a file
np.save('camera_poses.npy', camera_poses)