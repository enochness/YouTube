#ifndef MLP_H
#define MLP_H

typedef struct {
    double a;
    double z;

    double* w;
    double* gradw;
    double b;
    double gradb;
} Neuron;

typedef struct {
    int num_neurons;
    int num_inputs;
    Neuron* neuron;
} Layer;

typedef struct {
    int num_layers;
    Layer* layer;
} Mlp;

void init_mlp(Mlp* mlp, const int* dim, int num_layers);
void free_mlp(Mlp* mlp);
double forward(Mlp* mlp, int input[8][3], int sample);
void backward(Mlp* mlp, int input[8][3], int output[8], int sample);
void update(Mlp* mlp, float lr);

#endif

