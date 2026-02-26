for trial in 0; do
    for d in cifar10 cifar100; do
        for p in 0.99 0.999; do
            python3 main.py ${d} --datapath data/CIFAR -a vgg --layers 19 -C -g 0 -P --prune-freq 16 --prune-rate ${p} --prune-imp L2 \
            --epochs 300 --batch-size 128 --lr 0.1 --wd 5e-4 --nesterov --scheduler multistep --milestones 150 225 --gamma 0.1 \
            --alpha 20.0 --beta 25.0 --warmup_epoch 180 --target_epoch 225 --freeze_epoch 250 --DWA --exp vgg19_${d}_DWA_p${p}_trial${trial}
        done
    done
done
