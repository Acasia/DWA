for trial in 0; do
   for d in imagenet; do
        for p in 0.8 0.9 0.98; do
            python3 main.py ${d} --datapath data/ImageNet -a resnet --layers 50 -C -g 0 -P --prune-freq 16 --prune-rate ${p} --prune-imp L2 \
            --epochs 100 --batch-size 128 --lr 0.1 --wd 1e-4 --nesterov --scheduler multistep_imagenet --gamma 0.1 \
            --alpha 20.0 --beta 25.0 --warmup_epoch 70 --target_epoch 80 --freeze_epoch 90 --DWA --exp resnet50_${d}_DWA_p${p}_trial${trial}
       done
   done
done
