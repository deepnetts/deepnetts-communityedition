/**
 *  DeepNetts is pure Java Deep Learning Library with support for Backpropagation
 *  based learning and image recognition.
 *
 *  Copyright (C) 2017  Zoran Sevarac <sevarac@gmail.com>
 *
 * This file is part of DeepNetts.
 *
 * DeepNetts is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 *
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General
 * Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with
 * this program. If not, see <https://www.gnu.org/licenses/>.package
 * deepnetts.core;
 */
package deepnetts.net.layers;

import deepnetts.core.DeepNetts;
import deepnetts.net.Mode;
import deepnetts.net.NetworkType;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.train.opt.OptimizerType;
import deepnetts.tensor.TensorBase;
import java.io.Serializable;
import deepnetts.net.layers.activation.ActivationFunction;
import deepnetts.net.train.opt.Optimizer;
import deepnetts.net.weights.RandomWeightsType;
import deepnetts.tensor.Tensor1D;
import deepnetts.util.DeepNettsThreadPool;

/**
 * The base class of all layers. It holds what every layer has: its size,
 * its connections to the previous and next layer, its input, output and
 * error tensors, its weights, its activation function and its training
 * settings.
 *
 * <p>A subclass implements {@link #init()}, {@link #forward()},
 * {@link #backward()} and {@link #applyWeightChanges()}. Network builders
 * connect layers with {@link #setPrevLayer(AbstractLayer)} and
 * {@link #setNextlayer(AbstractLayer)}, then call {@code init()}; the
 * trainer sets the training settings, such as the learning rate and the
 * optimizer.
 *
 * <p>Layers are saved as part of a model. Fields marked {@code transient},
 * such as the thread pool, are not saved; {@link #initTransientFields()}
 * creates them again.
 *
 * @param <I> the type of the input tensor
 * @param <O> the type of the output tensor
 * @param <W> the type of the weights tensor
 * @see deepnetts.net.layers
 * @since 4.0.0
 */
public abstract class AbstractLayer<I extends TensorBase, O extends TensorBase, W extends TensorBase> implements Layer<O>, Serializable {

    private static final long serialVersionUID = -3972836675081087082L;

    /**
     * The previous layer in the network, or {@code null} for the input layer.
     *
     * @serial
     */
    protected AbstractLayer prevLayer;

    /**
     * The next layer in the network, or {@code null} for the output layer.
     *
     * @serial
     */
    protected AbstractLayer nextLayer;

    /**
     * The type of network this layer belongs to.
     *
     * @serial
     */
    protected NetworkType networkType;

    /**
     * The weights of the connections from the previous layer, or {@code null}
     * if this layer has none. In a fully connected layer, one row per neuron
     * and one column per input.
     *
     * @serial
     */
    protected W weights;

    /**
     * The inputs: the previous layer's outputs (the same tensor, not a
     * copy), or the network's input in the input layer.
     *
     * @serial
     */
    protected I inputs;

    /**
     * The outputs of this layer.
     *
     * @serial
     */
    protected O outputs;

    /**
     * The errors (deltas) of this layer, computed in the backward pass. Same
     * shape as {@link #outputs}.
     *
     * @serial
     */
    protected O deltas; //

    /**
     * The weight changes computed in the current and in the previous training
     * step. Some optimizers, such as momentum, use the previous change.
     *
     * @serial
     */
    protected W deltaWeights, prevDeltaWeights;

    /**
     * The gradients of the loss with respect to the weights, computed in the
     * backward pass.
     *
     * @serial
     */
    protected W gradients; // ovo moze biti transient polje ali mora da se reinicijalizuje prilikom deserijalziacije

    /**
     * The activation function, created from {@link #activationType}.
     *
     * @serial
     */
    protected ActivationFunction activation;

    /**
     * The type of the activation function.
     *
     * @serial
     */
    protected ActivationType activationType;

    /**
     * The learning rate. The default is 0.1; the trainer sets it before
     * training.
     *
     * @serial
     */
    protected float learningRate = 0.1f;

    /**
     * The momentum. The default is 0.
     *
     * @serial
     */
    protected float momentum = 0f;

    /**
     * The L2 and L1 regularization factors. The default for both is 0.
     *
     * @serial
     */
    protected float regL2 = 0, regL1 = 0;

    /**
     * The type of the optimizer. The default is SGD.
     *
     * @serial
     */
    protected OptimizerType optimizerType = OptimizerType.SGD;

    /**
     * Whether this layer processes a batch of samples at a time.
     *
     * @serial
     */
    protected boolean batchMode = false;
    /**
     * The number of samples in a batch.
     *
     * @serial
     */
    protected int batchSize = 0;

    /**
     * The size of this layer. A fully connected layer has {@code width}
     * neurons, and a height and depth of 1. A convolutional layer has
     * {@code depth} channels of {@code height} rows and {@code width} columns.
     *
     * @serial
     */
    protected int width, height, depth; // layer dimensions - width and height

    // biases are used by output, fully connected and convolutional layers   
    /**
     * The biases, one per neuron or per filter, or {@code null} if this layer
     * has none.
     *
     * @serial
     */
    protected Tensor1D biases;
    /**
     * The bias changes computed in the current training step.
     *
     * @serial
     */
    protected Tensor1D deltaBiases;
    /**
     * The bias changes computed in the previous training step.
     *
     * @serial
     */
    protected Tensor1D prevDeltaBiases;

    /**
     * Whether training changes the weights of this layer. The default is
     * {@code true}.
     *
     * @serial
     */
    protected boolean trainable = true;

    /**
     * The optimizer that computes the weight changes, or {@code null} until
     * {@link #setOptimizerType(OptimizerType)} is called.
     *
     * @serial
     */
    protected Optimizer optimizer;

    /**
     * The weight initialization method. Not used by the layers in this
     * package.
     *
     * @serial
     */
    protected RandomWeightsType randomWeightsType = RandomWeightsType.XAVIER;

   // protected transient AcceleratorHandle cudaHandles;
    /**
     * The forward-pass implementation, chosen by the subclass. Not saved.
     */
    protected transient Forward forwardImpl;
    /**
     * The backward-pass implementation, chosen by the subclass. Not saved.
     */
    protected transient Backward backwardImpl;
    /**
     * The thread pool for multithreaded passes, or {@code null}. Not saved.
     */
    protected transient DeepNettsThreadPool threadPool;
    /**
     * The number of threads used by this layer. Not saved.
     */
    protected transient int numThreads;

    /**
     * Whether the network is training or making predictions. Not saved.
     */
    protected transient Mode mode;

    /**
     * Creates a layer with the given activation function.
     *
     * @param activationType the type of the activation function
     */
    public AbstractLayer(ActivationType activationType) {
        this.activationType = activationType;
        this.activation = ActivationFunction.create(activationType);
    }

    /**
     * Prepares this layer for use: creates its outputs, deltas and weights,
     * sized from the previous layer. Network builders call this method after
     * connecting the layers.
     */
    public abstract void init();

    /**
     * {@inheritDoc}
     */
    @Override
    public abstract void forward();

    /**
     * {@inheritDoc}
     */
    @Override
    public abstract void backward();

    /**
     * Adds the weight changes computed by {@link #backward()} to the weights.
     * Does nothing in layers without weights, or if this layer is not
     * {@linkplain #isTrainable() trainable}.
     */
    public abstract void applyWeightChanges();

    /**
     * Returns the width of this layer. See {@link #width}.
     * 
     * @return the width
     */
    public int getWidth() {
        return width;
    }

    /**
     * Returns the height of this layer. See {@link #width}.
     * 
     * @return the height
     */
    public int getHeight() {
        return height;
    }

    /**
     * Returns the depth (number of channels) of this layer.
     * 
     * @return the depth
     */
    public int getDepth() {
        return depth;
    }

    /**
     * Returns the previous layer.
     * 
     * @return the previous layer, or {@code null} for the input layer
     */
    public AbstractLayer getPrevlayer() {
        return prevLayer;
    }

    /**
     * Sets the previous layer. Call it before {@link #init()}.
     * 
     * @param prevLayer the previous layer
     */
    public void setPrevLayer(AbstractLayer prevLayer) {
        this.prevLayer = prevLayer;
    }

    /**
     * Sets the next layer.
     * 
     * @param nextlayer the next layer
     */
    public void setNextlayer(AbstractLayer nextlayer) {
        this.nextLayer = nextlayer;
    }

    /**
     * Returns the next layer.
     * 
     * @return the next layer, or {@code null} for the output layer
     */
    public AbstractLayer getNextLayer() {
        return nextLayer;
    }

    /**
     * Returns the type of network this layer belongs to.
     * 
     * @return the network type, or {@code null} if not set
     */
    public NetworkType getNetworkType() {
        return networkType;
    }

    /**
     * Sets the type of network this layer belongs to.
     * 
     * @param networkType the network type
     */
    public void setNetworkType(NetworkType networkType) {
        this.networkType = networkType;
    }

    /**
     * Returns the weights of this layer. The tensor is not a copy.
     * 
     * @return the weights, or {@code null} if this layer has none
     */
    public W getWeights() {
        return weights;
    }

    /**
     * Returns the biases of this layer. The tensor is not a copy.
     * 
     * @return the biases, or {@code null} if this layer has none
     */
    public Tensor1D getBiases() {
        return biases;
    }

    /**
     * Replaces the biases of this layer. The tensor is used as it is, not
     * copied, and must have one value per neuron or filter.
     * 
     * @param biases the new biases
     */
    public void setBiases(Tensor1D biases) {
        this.biases = biases;
    }

    /**
     * {@inheritDoc}
     * 
     * @return {@inheritDoc}
     */
    @Override
    public final O getOutputs() {
        return outputs;
    }

    /**
     * {@inheritDoc}
     * 
     * @return {@inheritDoc}
     */
    @Override
    public final O getDeltas() {
        return deltas;
    }

    /**
     * Returns the gradients of the loss with respect to the weights, from the
     * last backward pass.
     * 
     * @return the gradients, or {@code null} if this layer has none
     */
    public final W getGradients() {
        return gradients;
    }

    /**
     * Returns the weight changes computed in the last backward pass.
     * 
     * @return the weight changes
     */
    public W getDeltaWeights() {
        return deltaWeights;
    }

    /**
     * Returns the weight changes from the training step before the last one.
     * 
     * @return the previous weight changes
     */
    public W getPrevDeltaWeights() {
        return prevDeltaWeights;
    }

    /**
     * Replaces the previous weight changes.
     * 
     * @param prevDeltaWeights the previous weight changes
     */
    public void setPrevDeltaWeights(W prevDeltaWeights) {
        this.prevDeltaWeights = prevDeltaWeights;
    }

    /**
     * Returns the bias changes from the training step before the last one.
     * 
     * @return the previous bias changes
     */
    public Tensor1D getPrevDeltaBiases() {
        return prevDeltaBiases;
    }

    /**
     * Returns the bias changes computed in the last backward pass.
     * 
     * @return the bias changes
     */
    public Tensor1D getDeltaBiases() {
        return deltaBiases;
    }

    /**
     * Replaces the outputs tensor of this layer. The next layer still reads
     * the old tensor until it is initialized again.
     * 
     * @param outputs the new outputs
     */
    public final void setOutputs(O outputs) {
        this.outputs = outputs;
    }

    /**
     * Replaces the weights of this layer. The tensor is used as it is, not
     * copied, and must have the same shape as the current weights.
     * 
     * @param weights the new weights
     */
    public void setWeights(W weights) {
        this.weights = weights;
    }

    /**
     * Sets the weights of this layer from a string of comma-separated numbers,
     * in storage order. See
     * {@link TensorBase#setValuesFromString(String)}, including its warning
     * about the last value. This layer must have weights.
     *
     * @param weightStr the weights, as comma-separated numbers
     */
    public void setWeights(String weightStr) {
        weights.setValuesFromString(weightStr);
    }

    /**
     * Replaces the deltas tensor of this layer.
     * 
     * @param deltas the new deltas
     */
    public final void setDeltas(O deltas) {
        this.deltas = deltas;
    }

    /**
     * Returns the activation function of this layer.
     * 
     * @return the activation function, or {@code null} for a softmax layer
     */
    public ActivationFunction getActivation() {
        return activation;
    }

//    public void setActivation(ActivationFunction activation) {
//        this.activation = activation;
//    }
    /**
     * Returns the optimizer of this layer.
     * 
     * @return the optimizer, or {@code null} until
     *         {@link #setOptimizerType(OptimizerType)} is called
     */
    public Optimizer getOptimizer() {
        return optimizer;
    }

    /**
     * Returns the learning rate of this layer.
     * 
     * @return the learning rate
     */
    public float getLearningRate() {
        return learningRate;
    }

    /**
     * Sets the learning rate of this layer. The trainer calls this method
     * before training.
     *
     * @param learningRate the learning rate
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#learning-rate">Learning rate (glossary)</a>
     */
    public void setLearningRate(float learningRate) {
        this.learningRate = learningRate;
    }

    /**
     * Returns whether this layer processes a batch of samples at a time.
     * 
     * @return {@code true} in batch mode
     */
    public boolean isBatchMode() {
        return batchMode;
    }

    /**
     * Sets whether this layer processes a batch of samples at a time. The
     * trainer calls this method before training.
     * 
     * @param batchMode {@code true} for batch mode
     */
    public void setBatchMode(boolean batchMode) {
        this.batchMode = batchMode;
    }

    /**
     * Returns the number of samples in a batch.
     * 
     * @return the batch size
     */
    public int getBatchSize() {
        return batchSize;
    }

    /**
     * Sets the number of samples in a batch. The trainer calls this method
     * before training.
     * 
     * @param batchSize the batch size
     */
    public void setBatchSize(int batchSize) {
        this.batchSize = batchSize;
    }

    /**
     * Sets the momentum of this layer.
     * 
     * @param momentum the momentum
     */
    public void setMomentum(float momentum) {
        this.momentum = momentum;
    }

    /**
     * Returns the momentum of this layer.
     * 
     * @return the momentum
     */
    public float getMomentum() {
        return momentum;
    }

    /**
     * Returns the type of the optimizer.
     * 
     * @return the optimizer type
     */
    public OptimizerType getOptimizerType() {
        return optimizerType;
    }

    /**
     * Sets the type of the optimizer, and creates a new optimizer of that type
     * for this layer. Any state of the old optimizer is lost.
     *
     * @param optType the optimizer type
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#optimizer">Optimizer (glossary)</a>
     */
    public void setOptimizerType(OptimizerType optType) {
        this.optimizerType = optType;
        optimizer = Optimizer.create(optType, this);
    }

    /**
     * Returns the type of the activation function.
     * 
     * @return the activation type
     */
    public ActivationType getActivationType() {
        return activationType;
    }

    /**
     * Sets the type of the activation function, and creates the function.
     *
     * <p>For {@link ActivationType#SOFTMAX SOFTMAX}, only the type changes; the
     * old activation function stays.
     *
     * @param activationType the activation type
     */
    public final void setActivationType(ActivationType activationType) {
        this.activationType = activationType;
        if (activationType != ActivationType.SOFTMAX) this.activation = ActivationFunction.create(activationType); // we use different layer for softmax
    }
    
    /**
     * Returns the sum of the absolute values of the weights (their L1 norm),
     * used for L1 regularization. This layer must have weights.
     *
     * @return the sum of the absolute weights
     */
    public float getL1WeightSum() {
        return weights.sumAbs();
    }

    /**
     * Returns the sum of the squared weights, used for L2 regularization.
     * This layer must have weights.
     *
     * @return the sum of the squared weights
     */
    public float getL2WeightSum() {
        return weights.sumSqr();
    }

    /**
     * Returns the L2 regularization factor.
     * 
     * @return the L2 factor
     */
    public float getL2Regularization() {
        return regL2;
    }

    /**
     * Sets the L2 regularization factor.
     * 
     * @param regL2 the L2 factor; 0 turns L2 regularization off
     */
    public void setL2Regularization(float regL2) {
        this.regL2 = regL2;
    }

    /**
     * Returns the L1 regularization factor.
     * 
     * @return the L1 factor
     */
    public float getL1Regularization() {
        return regL1;
    }

    /**
     * Sets the L1 regularization factor.
     * 
     * @param regL1 the L1 factor; 0 turns L1 regularization off
     */
    public void setL1Regularization(float regL1) {
        this.regL1 = regL1;
    }

    /**
     * Returns whether training changes the weights of this layer.
     * 
     * @return {@code true} if the weights can change
     */
    public boolean isTrainable() {
        return trainable;
    }

    /**
     * Sets whether training changes the weights of this layer. Set it to
     * {@code false} to keep the weights of this layer fixed, for example after
     * loading pretrained weights.
     *
     * @param trainable {@code false} to freeze the weights
     */
    public void setTrainable(boolean trainable) {
        this.trainable = trainable;
    }

    /**
     * Creates the fields that are not saved with the model, such as the
     * forward and backward implementations. Called by {@code init()} in most
     * layers, and for every layer when a model is loaded.
     *
     * <p>This implementation does nothing.
     */
    public void initTransientFields() {

    }

//    public void setCudaHandles(AcceleratorHandle cudaHandles) {
//        this.cudaHandles = cudaHandles;
//    }

    /**
     * Returns the forward-pass implementation chosen for this layer.
     * 
     * @return the forward implementation, or {@code null} if not created
     */
    public Forward getForwardAcc() {
        return forwardImpl;
    }

    /**
     * Returns the backward-pass implementation chosen for this layer.
     * 
     * @return the backward implementation, or {@code null} if not created
     */
    public Backward getBackwardAcc() {
        return backwardImpl;
    }
    
    /**
     * Returns whether the network is training or making predictions.
     * 
     * @return the mode, or {@code null} if not set
     */
    public Mode getMode() {
        return mode;
    }

    /**
     * Sets whether the network is training or making predictions.
     * 
     * @param mode the mode
     */
    public void setMode(Mode mode) {
        this.mode = mode;
    }

    /**
     * Sets the thread pool for multithreaded passes. Network builders call
     * this method when more than one thread is allowed.
     * 
     * @param threadPool the thread pool
     */
    public void setThreadPool(DeepNettsThreadPool threadPool) {
        this.threadPool = threadPool;
    }

    /**
     * Returns how many threads to use for a computation over the given number
     * of elements: 1 below 256 elements, rising to 12 for more than a million,
     * and never more than {@link DeepNetts#getMaxThreads()}.
     *
     * @param numElements the number of elements to compute
     * @return the number of threads
     */
    protected int getNumThreads(int numElements) {
        final int maxTreads = DeepNetts.getInstance().getMaxThreads();
        int numThr = 0;
        // ovde zapravo treba vracati max threads
        if (numElements < 256) {
            return 1; // verovatno negd eizmedju ima i 2 - tipa 16 * 16 = 256
        } else if (numElements < 1024) {
            numThr = 2; // verovatno negd eizmedju ima i 2 - tipa 16 * 16 = 256
        } else if (numElements < 4096) {
            numThr = 3;
        } else if (numElements < 9216) {
            numThr = 3;
        } else if (numElements < 16384) {
            numThr = 4;
        } else if (numElements < 65536) {
            numThr = 4;
        } else if (numElements < 262144) {
            numThr = 5;
        } else if (numElements < 1048576) {
            numThr = 10;
        } else if (numElements < 4194304) {
            numThr = 12;
        } //else if (numElements >= 4194304) numThr= 12;
        else {
            numThr = 12;
        }

        if (numThr > maxTreads) {
            numThr = maxTreads;
        }

        return numThr;
    }

}
