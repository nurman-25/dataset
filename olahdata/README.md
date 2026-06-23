# Olah Data Faster R-CNN

Folder ini berisi skrip untuk:

1. cek dataset VOC dari `dataset_voc`
2. normalisasi label yang typo / beda penulisan
3. split dataset train/val
4. training Faster R-CNN
5. inference hasil model

Urutan pakai:

1. `python normalize_labels.py --ann_dir ..\dataset_voc\annotations --map_file label_map.json`
2. `python prepare_split.py --images_dir ..\dataset_voc\images --ann_dir ..\dataset_voc\annotations --output_dir ..\dataset_split`
3. `python train_faster_rcnn.py --data_dir ..\dataset_split\images\train --ann_dir ..\dataset_split\annotations\train --val_data_dir ..\dataset_split\images\val --val_ann_dir ..\dataset_split\annotations\val --output_dir ..\model_fasterrcnn`
4. `python infer.py --checkpoint ..\model_fasterrcnn\best_fasterrcnn.pth --source ..\dataset_voc\images\produk_001.jpg`

Catatan:
- Dataset kamu saat ini bisa dilatih, tetapi label masih perlu dirapikan supaya jumlah class tidak terlalu banyak.
- Kalau label dibiarkan apa adanya, model akan belajar terlalu banyak class yang sebenarnya mirip.
