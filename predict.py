import torch
import cv2
import os
import glob
import numpy as np
from torchvision import transforms
from PIL import Image
from models import vgg19
import argparse

def predict_folder(image_folder, model_path, device_id='0', save_dir='results_cross_dataset'):
    os.environ['CUDA_VISIBLE_DEVICES'] = device_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("載入模型中...")
    model = vgg19()
    model.to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.eval()

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 抓取資料夾內所有 jpg, png 圖片
    image_paths = glob.glob(os.path.join(image_folder, '*.[jp][pn]*'))
    
    if not image_paths:
        print(f"在 {image_folder} 找不到任何圖片！")
        return

    print(f"找到 {len(image_paths)} 張圖片，開始進行跨資料集推論：")
    print("-" * 40)

    for img_path in image_paths:
        img_name = os.path.basename(img_path)
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.set_grad_enabled(False):
            outputs, _ = model(img_tensor)
        
        pred_count = torch.sum(outputs).item()
        print(f"[{img_name}] AI 預測人數: {pred_count:.1f} 人")

        vis_img = outputs[0, 0].cpu().numpy()
        vis_img = (vis_img - vis_img.min()) / (vis_img.max() - vis_img.min() + 1e-5)
        vis_img = (vis_img * 255).astype(np.uint8)
        vis_img = cv2.applyColorMap(vis_img, cv2.COLORMAP_JET)
        
        save_path = os.path.join(save_dir, f"heatmap_{img_name}")
        cv2.imwrite(save_path, vis_img)
    
    print("-" * 40)
    print(f"🎉 全部處理完成！熱力圖已儲存至 [{save_dir}] 資料夾。")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DM-Count Folder Inference')
    parser.add_argument('--folder', type=str, required=True, help='Path to the input image folder')
    parser.add_argument('--model', type=str, required=True, help='Path to the trained model (.pth)')
    args = parser.parse_args()

    predict_folder(args.folder, args.model)
    