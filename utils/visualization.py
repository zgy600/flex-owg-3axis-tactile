import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

def visualize_test_results(y_true, y_pred_dict, save_path, idx):
    os.makedirs(save_path, exist_ok=True)
    colors = {
        'Ground Truth': 'blue',
        'SimpleNN': 'red',
        'CNN': 'green',
        'LSTM': 'orange',
        'LinearRegression': 'purple',
        'RidgeRegression': 'brown',
        'RandomForest': 'cyan',
        'GradientBoosting': 'magenta'
    }
    
    # Determine axis limits to include all points
    all_fx = [y_true[0]] + [y_pred[0] for y_pred in y_pred_dict.values()]
    all_fy = [y_true[1]] + [y_pred[1] for y_pred in y_pred_dict.values()]
    all_fz = [y_true[2]] + [y_pred[2] for y_pred in y_pred_dict.values()]

    fx_min, fx_max = min(all_fx) - 1, max(all_fx) + 1
    fy_min, fy_max = min(all_fy) - 1, max(all_fy) + 1
    fz_min, fz_max = min(all_fz) - 1, max(all_fz) + 1

    # fx-fy plane
    plt.figure()
    plt.quiver(0, 0, y_true[0], y_true[1], angles='xy', scale_units='xy', scale=1, color=colors['Ground Truth'], label='Ground Truth')
    for model_name, y_pred in y_pred_dict.items():
        plt.quiver(0, 0, y_pred[0], y_pred[1], angles='xy', scale_units='xy', scale=1, color=colors[model_name], label=f'pred_{model_name}')
    plt.xlim([fx_min, fx_max])
    plt.ylim([fy_min, fy_max])
    plt.xlabel('fx')
    plt.ylabel('fy')
    plt.axhline(0, color='grey', lw=0.5)
    plt.axvline(0, color='grey', lw=0.5)
    plt.title(f'Test Point {idx} - fx-fy Plane')
    plt.legend()
    plt.savefig(os.path.join(save_path, f'test_{idx}_fx_fy.png'))
    plt.close()

    # fz plane
    plt.figure()
    plt.quiver(0, 0, 0, y_true[2], angles='xy', scale_units='xy', scale=1, color=colors['Ground Truth'], label='Ground Truth')
    for model_name, y_pred in y_pred_dict.items():
        plt.quiver(0, 0, 0, y_pred[2], angles='xy', scale_units='xy', scale=1, color=colors[model_name], label=f'pred_{model_name}')
    plt.xlim([-1, 1])
    plt.ylim([fz_min, fz_max])
    plt.xlabel('Index')
    plt.ylabel('fz')
    plt.axhline(0, color='grey', lw=0.5)
    plt.axvline(0, color='grey', lw=0.5)
    plt.title(f'Test Point {idx} - fz Plane')
    plt.legend()
    plt.savefig(os.path.join(save_path, f'test_{idx}_fz.png'))
    plt.close()

    # 3D plot for fx-fy-fz
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.quiver(0, 0, 0, y_true[0], y_true[1], y_true[2], color=colors['Ground Truth'], label='Ground Truth')
    for model_name, y_pred in y_pred_dict.items():
        ax.quiver(0, 0, 0, y_pred[0], y_pred[1], y_pred[2], color=colors[model_name], label=f'pred_{model_name}')
    ax.set_xlim([fx_min, fx_max])
    ax.set_ylim([fy_min, fy_max])
    ax.set_zlim([fz_min, fz_max])
    ax.set_xlabel('fx')
    ax.set_ylabel('fy')
    ax.set_zlabel('fz')
    ax.set_title(f'Test Point {idx} - fx-fy-fz')
    plt.legend()
    plt.savefig(os.path.join(save_path, f'test_{idx}_fx_fy_fz.png'))
    plt.close()
