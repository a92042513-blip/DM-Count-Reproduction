import argparse
import torch
import os
import numpy as np
import datasets.crowd as crowd
from models import vgg19

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test ')
    parser.add_argument('--device', default='0', help='assign device')
    parser.add_argument('--crop-size', type=int, default=512,
                        help='the crop size of the train image')
    parser.add_argument('--model-path', type=str, default='pretrained_models/model_qnrf.pth',
                        help='saved model path')
    parser.add_argument('--data-path', type=str,
                        default='data/QNRF-Train-Val-Test',
                        help='saved model path')
    parser.add_argument('--dataset', type=str, default='qnrf',
                        help='dataset name: qnrf, nwpu, sha, shb')
    parser.add_argument('--pred-density-map-path', type=str, default='',
                        help='save predicted density maps when pred-density-map-path is not empty.')

    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device  # set vis gpu
    device = torch.device('cuda')

    model_path = args.model_path
    crop_size = args.crop_size
    data_path = args.data_path
    if args.dataset.lower() == 'qnrf':
        dataset = crowd.Crowd_qnrf(os.path.join(data_path, 'test'), crop_size, 8, method='val')
    elif args.dataset.lower() == 'nwpu':
        dataset = crowd.Crowd_nwpu(os.path.join(data_path, 'val'), crop_size, 8, method='val')
    elif args.dataset.lower() == 'sha' or args.dataset.lower() == 'shb':
        dataset = crowd.Crowd_sh(os.path.join(data_path, 'test_data'), crop_size, 8, method='val')
    else:
        raise NotImplementedError
        
    # 🌟 修改點 1：將 num_workers 改為 0，避免 Windows 的多進程報錯
    dataloader = torch.utils.data.DataLoader(dataset, 1, shuffle=False,
                                             num_workers=0, pin_memory=True)

    if args.pred_density_map_path:
        import cv2
        if not os.path.exists(args.pred_density_map_path):
            os.makedirs(args.pred_density_map_path)

    model = vgg19()
    model.to(device)
    
    # 🌟 修改點 2：加入 map_location 與 weights_only=False 消除警告
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.eval()
    
    image_errs = []
    for inputs, count, name in dataloader:
        inputs = inputs.to(device)
        assert inputs.size(0) == 1, 'the batch size should equal to 1'
        with torch.set_grad_enabled(False):
            outputs, _ = model(inputs)
        img_err = count[0].item() - torch.sum(outputs).item()

        print(f"圖片: {name[0]} | 誤差: {img_err:.2f} | 實際人數: {count[0].item():.1f} | 預測人數: {torch.sum(outputs).item():.1f}")
        image_errs.append(img_err)

        if args.pred_density_map_path:
            vis_img = outputs[0, 0].cpu().numpy()
            # normalize density map values from 0 to 1, then map it to 0-255.
            vis_img = (vis_img - vis_img.min()) / (vis_img.max() - vis_img.min() + 1e-5)
            vis_img = (vis_img * 255).astype(np.uint8)
            vis_img = cv2.applyColorMap(vis_img, cv2.COLORMAP_JET)
            cv2.imwrite(os.path.join(args.pred_density_map_path, str(name[0]) + '.png'), vis_img)

    image_errs = np.array(image_errs)
    mse = np.sqrt(np.mean(np.square(image_errs)))
    mae = np.mean(np.abs(image_errs))
    print('\n' + '='*50)
    print(f'🎉 最終測試成績單 (模型: {model_path})')
    print(f'MAE (平均絕對誤差): {mae:.2f}')
    print(f'MSE (均方誤差): {mse:.2f}')
    print('='*50 + '\n')