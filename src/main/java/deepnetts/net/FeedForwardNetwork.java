package deepnetts.net;

import deepnetts.core.DeepNetts;
import deepnetts.net.layers.AbstractLayer;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.layers.DropoutLayer;
import deepnetts.net.layers.FullyConnectedLayer;
import deepnetts.net.layers.InputLayer;
import deepnetts.net.layers.OutputLayer;
import deepnetts.net.layers.SoftmaxOutputLayer;
import deepnetts.net.layers.activation.ActivationFunction;
import deepnetts.net.loss.BinaryCrossEntropyLoss;
import deepnetts.net.loss.CrossEntropyLoss;
import deepnetts.net.loss.LossFunction;
import deepnetts.net.loss.LossType;
import deepnetts.net.loss.MeanSquaredErrorLoss;
import deepnetts.net.train.BackpropagationTrainer;
import deepnetts.util.DeepNettsException;
import deepnetts.util.RandomGenerator;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.Tensor4D;
import deepnetts.tensor.TensorBase;

/**
 * A feed-forward network: layers in a row, where each layer's outputs are
 * the next layer's inputs. Use it for tables of numbers, for both
 * <a href="https://www.deepnetts.com/cookbook/glossary/#regression">regression</a> and
 * <a href="https://www.deepnetts.com/cookbook/glossary/#classification">classification</a>.
 *
 * <p>The usual network has an input layer, one or more fully connected
 * hidden layers and an output layer. Create it with {@link #builder()};
 * the package description has a complete example. The output layer and
 * the loss function decide the task:
 *
 * <table class="striped">
 *   <caption>Output layer and loss for each task</caption>
 *   <thead>
 *     <tr><th scope="col">Task</th><th scope="col">Output layer</th>
 *         <th scope="col">Loss</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row">regression</th>
 *         <td>{@code addOutputLayer(1, ActivationType.LINEAR)}</td>
 *         <td>{@code MEAN_SQUARED_ERROR}</td></tr>
 *     <tr><th scope="row">yes or no</th>
 *         <td>{@code addOutputLayer(1, ActivationType.SIGMOID)}</td>
 *         <td>{@code CROSS_ENTROPY}</td></tr>
 *     <tr><th scope="row">one of K classes</th>
 *         <td>{@code addOutputLayer(K, ActivationType.SOFTMAX)}</td>
 *         <td>{@code CROSS_ENTROPY}</td></tr>
 *   </tbody>
 * </table>
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#feed-forward-network">Glossary: feed-forward
 *      network</a>
 * @see <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/">Developer guide: creating a model</a>
 * @since 4.0.0
 */
public final class FeedForwardNetwork extends NeuralNetwork<BackpropagationTrainer> {
                                                 
    private static final long serialVersionUID = 5819940381359274290L;
        
    private transient TensorBase inputTensor; // should be transient for compatibility with community version

    /**
     * Creates an empty network. Use {@link #builder()}.
     */
    private FeedForwardNetwork() {
        super();
        setTrainer(new BackpropagationTrainer(this));
    }

    /**
     * Sets the input from an array and computes the outputs of every layer.
     * You don't need it before {@link #predict(float...)}, which does both.
     *
     * @implNote After the network is loaded from a file, this method throws
     * {@code NullPointerException}, because the tensor it reuses is not
     * saved. Use {@link #setInput(TensorBase)} instead.
     *
     * @param inputs the inputs
     * @throws IllegalArgumentException if the number of inputs is not the
     *         input layer's size (width times batch size)
     */
    public void setInput(final float... inputs) {
        if (inputTensor.numElements() != inputs.length) {
            throw new IllegalArgumentException("Size of the input vector does not match the number of the inputs of network");
        }
        
        inputTensor.setValues(inputs); // also set size / diemnsions / shape of this vector - da li ova metoda da bude ovde??? mozda samo ff ne i zconv!
        setInput(inputTensor);
    }
    
    /**
     * Returns this network's outputs for the given inputs.
     *
     * <pre>{@code
     * float[] probabilities = net.predict(5.1f, 3.5f, 1.4f, 0.2f);
     * }</pre>
     *
     * @implNote After the network is loaded from a file, this method throws
     * {@code NullPointerException}, because the size check uses a tensor that
     * is not saved. Use {@link #predict(TensorBase)} instead. With a batch
     * input layer, the size check expects width times batch size inputs, so
     * this method cannot be used.
     *
     * @param inputs one value per input
     * @return the output layer's own array, which the next prediction
     *         overwrites; copy it to keep it
     * @throws IllegalArgumentException if the number of inputs does not match
     *         the input layer
     */
    public float[] predict(float... inputs) {
        if (inputTensor.numElements() != inputs.length) {
            throw new IllegalArgumentException("Size of the input vector does not match the number of the inputs of a network");
        }
        
        setInput(Tensor1D.of(inputs));
        return getOutputAsTensor().getValues();
    }      
    
    /**
     * Returns this network's outputs for the given inputs.
     *
     * @param inputs the inputs
     * @return the output layer's own array
     * @deprecated Use {@link #predict(float...)}.
     */
    @Deprecated
    public float[] getOutput(final float[] inputs) {
        setInput(inputs);
        return getOutputAsTensor().getValues();
    }


    /**
     * Returns a new builder, the only way to create this network.
     *
     * @return a new builder
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * Adds layers in order and creates a {@link FeedForwardNetwork}.
     *
     * <p>Call the methods in this order: {@code addInputLayer}, the hidden
     * layers, {@code addOutputLayer}, {@code lossFunction}, then
     * {@code build}. Each method returns this builder, so the calls can be
     * chained.
     */
    public static class Builder {

        /**
         * FeedForwardNetwork network that will be created and configured using
         * this builder.
         */
        private final FeedForwardNetwork network = new FeedForwardNetwork();
        
        /**
         * Default activation type for the hidden layers
         */
        private ActivationType defaultActivationType = ActivationType.RELU;
        
        /**
         * Flag to indicate if defaultActivationType should be used by the
         * builder.
         */
        private boolean setDefaultActivation = false;

        /**
         * Adds the input layer, for one sample at a time. It must be the first
         * layer.
         *
         * @param layerWidth the number of inputs
         * @return this builder
         * @throws DeepNettsException if a layer was already added
         */
        public Builder addInputLayer(int layerWidth) {
            if (!network.getLayers().isEmpty()) throw new DeepNettsException("Input layer must be the first layer in the network!");
            InputLayer inLayer = new InputLayer(layerWidth);            
            network.addLayer(inLayer);
            network.setInputLayer(inLayer);
            network.inputTensor = new Tensor1D(layerWidth);

            return this;
        }
        
        /**
         * Adds the input layer, for a batch of samples at a time. The input is
         * then a {@code Tensor2D} with one column per sample. It must be the
         * first layer.
         *
         * @param layerWidth the number of inputs per sample
         * @param batchSize the number of samples in a batch
         * @return this builder
         * @throws DeepNettsException if a layer was already added
         */
        public Builder addInputLayer(int layerWidth, int batchSize) {
            if (!network.getLayers().isEmpty()) throw new DeepNettsException("Input layer must be the first layer in the network!");
            InputLayer inLayer = new InputLayer(layerWidth, batchSize);            
            network.addLayer(inLayer);
            network.setInputLayer(inLayer);
            network.inputTensor = new Tensor2D(layerWidth, batchSize);

            return this;
        }        
        
        /**
         * Adds the input layer, for a batch of samples, with the layout used
         * for GPU computation when {@code isGpu} is {@code true}. It must be
         * the first layer.
         *
         * @param layerWidth the number of inputs per sample
         * @param batchSize the number of samples in a batch
         * @param isGpu whether to use the GPU layout
         * @return this builder
         * @throws DeepNettsException if a layer was already added
         */
        public Builder addInputLayer(int layerWidth, int batchSize, boolean isGpu) {
            if (!network.getLayers().isEmpty()) throw new DeepNettsException("Input layer must be the first layer in the network!");
            InputLayer inLayer = new InputLayer(layerWidth, batchSize, isGpu);            
            network.addLayer(inLayer);
            network.setInputLayer(inLayer);
            network.inputTensor = new Tensor4D(batchSize, 1, layerWidth, 1);

            return this;
        }           

        /**
         * Adds a fully connected hidden layer. The activation is the builder's
         * default, {@code RELU}, or the one set by {@link
         * #hiddenActivationFunction(ActivationType)} before this call.
         *
         * @param layerWidth the number of neurons
         * @return this builder
         */
        public Builder addFullyConnectedLayer(int layerWidth) {
            FullyConnectedLayer layer = new FullyConnectedLayer(layerWidth, defaultActivationType);
            network.addLayer(layer);
            return this;
        }

        /**
         * Adds one fully connected hidden layer per given width. The activation
         * is the builder's default, {@code RELU}, or the one set by {@link
         * #hiddenActivationFunction(ActivationType)} before this call.
         *
         * @param layerWidths the number of neurons in each layer, in order
         * @return this builder
         */
        public Builder addHiddenFullyConnectedLayers(int... layerWidths) {
            for(int width : layerWidths) {
                FullyConnectedLayer layer = new FullyConnectedLayer(width, defaultActivationType);
                network.addLayer(layer);
            }
            return this;
        }

        /**
         * Adds a fully connected hidden layer with the given activation.
         *
         * @param layerWidth the number of neurons
         * @param activationType the activation function
         * @return this builder
         * @see <a href="https://www.deepnetts.com/cookbook/glossary/#activation-function">Glossary: activation
         *      function</a>
         */
        public Builder addFullyConnectedLayer(int layerWidth, ActivationType activationType) {
            FullyConnectedLayer layer = new FullyConnectedLayer(layerWidth, activationType);
            network.addLayer(layer);
            return this;
        }

        /**
         * Adds one fully connected hidden layer per given width, all with the
         * given activation.
         *
         * @param activationType the activation function of every layer
         * @param layerWidths the number of neurons in each layer, in order
         * @return this builder
         */
        public Builder addHiddenFullyConnectedLayers(ActivationType activationType, int... layerWidths) {
            for(int width : layerWidths) {
                FullyConnectedLayer layer = new FullyConnectedLayer(width, activationType);
                network.addLayer(layer);
            }
            return this;
        }

        /**
         * Adds a dropout layer, which in training sets each output of the
         * layer before it to 0 with the given probability. This reduces
         * overfitting.
         *
         * @param rate the probability of dropping an output, such as 0.2
         * @return this builder
         * @throws IllegalArgumentException if {@code rate} is less than 0, or
         *         is 1 or more
         */
        public Builder addDropoutLayer(float rate) {
            DropoutLayer layer = new DropoutLayer(rate);
            network.addLayer(layer);
            return this;
        }

        /**
         * Adds the given layer, such as a layer you wrote yourself.
         *
         * @param layer the layer
         * @return this builder
         */
        public Builder addLayer(AbstractLayer layer) {
            network.addLayer(layer);
            return this;
        }

        /**
         * Adds the output layer. It must be the last layer. With
         * {@code SOFTMAX} it is a {@link SoftmaxOutputLayer}.
         *
         * @param width the number of outputs: 1 for regression or a yes-or-no
         *        answer, or the number of classes
         * @param activationType the activation function: {@code LINEAR} for
         *        regression, {@code SIGMOID} for yes or no, {@code SOFTMAX} for
         *        one of several classes
         * @return this builder
         * @see <a href="https://www.deepnetts.com/cookbook/glossary/#output-layer">Glossary: output layer</a>
         */
        public Builder addOutputLayer(int width, ActivationType activationType) {
            OutputLayer outputLayer = null;
            if (activationType.equals(ActivationType.SOFTMAX)) {
                outputLayer = new SoftmaxOutputLayer(width);
            } else {
                outputLayer = new OutputLayer(width, activationType);
            }

            network.setOutputLayer(outputLayer);
            network.addLayer(outputLayer);

            return this;
        }
        

        /**
         * Sets the activation of the hidden layers added after this call
         * without an explicit activation. Layers added before it keep theirs.
         *
         * @param activationType the activation function
         * @return this builder
         */
        public Builder hiddenActivationFunction(ActivationType activationType) {
            this.defaultActivationType = activationType;
            setDefaultActivation = true;
            return this;
        }


        /**
         * Sets the loss function. With {@code CROSS_ENTROPY} and one output,
         * the loss is binary cross-entropy. Call it after
         * {@link #addOutputLayer(int, ActivationType)}.
         *
         * @param lossType the kind of loss
         * @return this builder
         * @throws NullPointerException if no output layer was added yet
         * @see <a href="https://www.deepnetts.com/cookbook/glossary/#loss-function">Glossary: loss function</a>
         */
        public Builder lossFunction(LossType lossType) {
            LossFunction loss = null;
            switch (lossType) {
                case MEAN_SQUARED_ERROR:
                    loss = new MeanSquaredErrorLoss(network);
                    break;
                case CROSS_ENTROPY:
                    if (network.getOutputLayer().getWidth() == 1) {
                        loss = new BinaryCrossEntropyLoss(network);
                    } else {
                        loss = new CrossEntropyLoss(network);
                    }
                    break;
            }
            network.setLossFunction(loss);
            return this;
        }

        /**
         * Sets the seed of the random numbers used to create the weights, so
         * that every run starts from the same weights.
         *
         * @apiNote The seed is global: it applies to every network and layer
         * created afterward, not only this one. Call it before {@code build}.
         *
         * @param seed the seed
         * @return this builder
         */
        public Builder randomSeed(long seed) {
            RandomGenerator.getDefault().initSeed(seed);
            return this;
        }

        /**
         * Connects the layers, creates their weights and returns the network.
         *
         * <p>This method does not check the network. Without an output layer or
         * a loss function it still returns a network, which fails later with a
         * {@code NullPointerException}.
         *
         * @return the network
         */
        public FeedForwardNetwork build() {

            // prodji kroz celu mrezu i inicijalizuj matrice tezina / konekcije
            // povezi sve lejere
            AbstractLayer prevLayer = null;

            // connect layers
            for (int i = 0; i < network.getLayers().size(); i++) {
                AbstractLayer layer = network.getLayers().get(i);
                layer.setPrevLayer(prevLayer);
                layer.setNetworkType(NetworkType.FEEDFORWARD);
                if (prevLayer != null) {
                    prevLayer.setNextlayer(layer);
                }
                prevLayer = layer;
            }

                        
            // init internal layer structures (weights, outputs, deltas etc. for each layer)
            for (AbstractLayer layer : network.getLayers()) {
                if (DeepNetts.getInstance().useCuda()) {
             //       layer.setCudaHandles(network.cudaHandles); // if use cuda                    
                }
                if (DeepNetts.getInstance().isMultithreaded()) {
                    layer.setThreadPool(network.threadPool);
                }
                                
                layer.init();
            }
            network.setThreadsBySize(false);

            // throw excption if loss is null - ili generalno nesto nije setovano kako treba
            return network;
        }

    }

}
