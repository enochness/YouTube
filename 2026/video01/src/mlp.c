#include <stdlib.h>
#include "../include/mlp.h"
#include "../include/functions.h"

void init_mlp(Mlp* mlp, const int* dim, int num_layers) {
    mlp->num_layers = num_layers;
    mlp->layer = malloc(mlp->num_layers * sizeof(Layer));

    for (int i = 0; i < mlp->num_layers; i++) {
        Layer* L = &mlp->layer[i];
        L->num_neurons = dim[i+1];
        L->num_inputs = dim[i];

        L->neuron = malloc(L->num_neurons * sizeof(Neuron));
        for (int j = 0; j < L->num_neurons; j++) {
            Neuron* N = &L->neuron[j];
            N->a = 0;
            N->z = 0;
            N->b = 0;

            N->w = malloc(L->num_inputs * sizeof(double));
            N->gradw = malloc(L->num_inputs * sizeof(double));
            for (int k = 0; k < L->num_inputs; k++) {
                N->w[k] = (double)rand() / RAND_MAX - 0.5;
            }
        }
    }
}

void free_mlp(Mlp* mlp) {
    for (int i = 0; i < mlp->num_layers; i++) {
        Layer* L = &mlp->layer[i];
        for (int j = 0; j < L->num_neurons; j++) {
            Neuron* N = &L->neuron[j];
            free(N->w);
            free(N->gradw);
        }
        free(L->neuron);
    }
    free(mlp->layer);
}

double forward(Mlp* mlp, int input[8][3], int sample) {
    for (int i = 0; i < mlp->num_layers; i++) {
        Layer* L = &mlp->layer[i];

        for (int j = 0; j < L->num_neurons; j++) {
            Neuron* N = &L->neuron[j];

            N->z = N->b;
            for (int k = 0; k < L->num_inputs; k++) {
                if (i == 0) {
                    N->z += input[sample][k] * N->w[k];
                } else {
                    N->z += mlp->layer[i-1].neuron[k].a * N->w[k];
                }
            }
            N->a = act(N->z);
        }
    }

    return mlp->layer[mlp->num_layers-1].neuron[0].a;
}

void backward(Mlp* mlp, int input[8][3], int output[8], int sample) {
    for (int i = mlp->num_layers - 1; i >= 0; i--) {
        Layer* L = &mlp->layer[i];

        for (int j = L->num_neurons - 1; j>= 0; j--) {
            Neuron* N = &L->neuron[j];

            if (i == mlp->num_layers - 1) {
                N->gradb = loss_der(N->a, output[sample]) *
                           act_der(N->a);
                for (int k = 0; k < L->num_inputs; k++) {
                    N->gradw[k] = N->gradb * N->a;
                }
            } else {
                N->gradb = 0;
                Layer* nextL = &mlp->layer[i+1];
                for (int k = 0; k < nextL->num_neurons; k++) {
                    N->gradb += nextL->neuron[k].gradb *
                                nextL->neuron[k].w[j];
                    N->gradb *= act_der(N->a);
                }
                for (int k = 0; k < L->num_inputs; k++) {
                    if (i == 0) {
                        N->gradw[k] = N->gradb * input[sample][k];
                    } else {
                        N->gradw[k] = N->gradb *
                                      mlp->layer[i-1].neuron[k].a;
                    }
                }
            }
        }
    }
}
/*
Last Layer
dL/db = dL/da * da/dz * dz/db
      = loss_der * act_der * 1
dL/dw = dL/da * da/dz * dz/dw
      = loss_der * act_der * x
      = dL/db * x

dL/db = dL/dz * dz/db = dL/dz

Not last layer...
dL/db = dL/da * da/dz * dz/db
      = (sum k dL/dz[i+1] * dz[i+1]/da) * act_der * 1
      = (sum k gradb[i+1] * w[i+1]) * act_der * 1
dL/dw = dL/db * x[i-1]
*/

void update(Mlp* mlp, float lr) {
    for (int i = 0; i < mlp->num_layers; i++) {
        Layer* L = &mlp->layer[i];

        for (int j = 0; j < L->num_neurons; j++) {
            Neuron* N = &L->neuron[j];

            N->b -= N->gradb * lr;
            for (int k = 0; k < L->num_inputs; k++) {
                N->w[k] -= N->gradw[k] * lr;
            }
        }
    }
}


