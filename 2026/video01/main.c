#include <stdio.h>
#include "include/functions.h"
#include "include/mlp.h"

const int EPOCH = 10000;
const float LR  = 0.01;
const int MLP_DIM[4] = {3, 8, 8, 1};
const int NUM_LAYERS = 3;

int main() {
    int xs[8][3] = {{0, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, 1, 1},
                    {1, 0, 0}, {1, 0, 1}, {1, 1, 0}, {1, 1, 1}};
    int ys[8]    = {0, 0, 0, 1, 0, 1, 1, 1};

    Mlp mlp;
    init_mlp(&mlp, MLP_DIM, NUM_LAYERS);

    for (int i = 1; i <= EPOCH; i++) {
        if (i == 1 || i % 1000 == 0) {
            printf("%s %d\n", "Epoch", i);
        }
        double totalLoss = 0;
        for (int j = 0; j < 8; j++) {
            double ypred = forward(&mlp, xs, j);
            totalLoss += loss(ypred, ys[j]);
            if (i == 1 || i % 1000 == 0) {
                printf("  %d %f\n", ys[j], ypred);
            }
            backward(&mlp, xs, ys, j);
            update(&mlp, LR);
        }
        if (i == 1 || i % 1000 == 0) {
            printf("  %s: %f\n", "Total Loss", totalLoss);
        }
        totalLoss = 0;
    }

    free_mlp(&mlp);

    return 0;
}


