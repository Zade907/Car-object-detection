import sys
import os
import pandas as pd
import time

# Add src to path
sys.path.append(os.path.abspath('src'))

try:
    from train import load_data, make_dataset, compare_optimizers
except ImportError as e:
    print(f"ImportError: {e}")
    sys.exit(1)

EPOCHS = 5

def run_short_pass():
    # 1. Load data
    df = load_data()
    
    # 2. Split train/val
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # 3. Build datasets
    train_ds = make_dataset(train_df, augment=True)
    val_ds = make_dataset(val_df, augment=False)
    
    # 4. Call compare_optimizers
    # Note: compare_optimizers returns a results list based on src/train.py logic. 
    # Usually it returns a list of dictionaries.
    results = compare_optimizers(train_ds, val_ds, optimizer_names=['SGD', 'RMSprop', 'Adagrad'], epochs=EPOCHS)
    
    # 5. Write outputs/optimizer_shortpass.csv
    # Mapping results to requested columns
    # Expected columns in results dict from compare_optimizers: 
    # optimizer, final_val_loss, best_val_loss, final_val_iou, best_val_iou, best_val_loss_epoch, best_val_iou_epoch, time_seconds
    
    df_results = pd.DataFrame(results)
    df_results['source'] = 'short_pass_5_epochs'
    
    if not os.path.exists('outputs'):
        os.makedirs('outputs')
    
    df_results.to_csv('outputs/optimizer_shortpass.csv', index=False)
    print("Short pass completed and saved to outputs/optimizer_shortpass.csv")

if __name__ == "__main__":
    run_short_pass()
