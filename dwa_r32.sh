for trial in 0; do
   for d in cifar10 cifar100; do
        for p in 0.9 0.95 0.98; do
            python3 main.py ${d} --datapath data/CIFAR -a resnet --layers 32 -C -g 0 -P --prune-freq 16 --prune-rate ${p} --prune-imp L2 \
            --epochs 160 --batch-size 64 --lr 0.1 --wd 1e-4 --nesterov --scheduler cosine --gamma 0.1 \
            --alpha 20.0 --beta 25.0 --warmup_epoch 120 --target_epoch 120 --freeze_epoch 145 --DWA --exp resnet32_${d}_DWA_p${p}_trial${trial}
       done
   done
done

