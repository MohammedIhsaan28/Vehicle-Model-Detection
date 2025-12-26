import os
import shutil
import random
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
def split_dataset(source_dir, train_dir, val_dir, split_ratio=0.8):
    classes = os.listdir(source_dir)
    for cls in classes:
        cls_path = os.path.join(source_dir, cls)
        if not os.path.isdir(cls_path):
            continue

        images = os.listdir(cls_path)
        random.shuffle(images)

        split_point = int(len(images) * split_ratio)
        train_images = images[:split_point]
        val_images = images[split_point:]

        train_cls_dir = os.path.join(train_dir, cls)
        val_cls_dir = os.path.join(val_dir, cls)
        os.makedirs(train_cls_dir, exist_ok=True)
        os.makedirs(val_cls_dir, exist_ok=True)

        for img in train_images:
            shutil.copy2(os.path.join(cls_path, img), os.path.join(train_cls_dir, img))

        for img in val_images:
            shutil.copy2(os.path.join(cls_path, img), os.path.join(val_cls_dir, img))

    print("Dataset split complete!")

if __name__ == "__main__":
    original_data_dir = "dataset/train_full"        # your original dataset
    train_dir = "dataset/train"
    val_dir = "dataset/validation"
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    split_dataset(original_data_dir, train_dir, val_dir)
