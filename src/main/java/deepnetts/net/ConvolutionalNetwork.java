package deepnetts.net;

import deepnetts.core.DeepNetts;
import deepnetts.net.layers.AbstractLayer;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.layers.ConvolutionalLayer;
import deepnetts.net.layers.DropoutLayer;
import deepnetts.net.layers.Filter;
import deepnetts.net.layers.Filters;
import deepnetts.net.layers.FlattenLayer;
import deepnetts.net.layers.FullyConnectedLayer;
import deepnetts.net.layers.InputLayer;
import deepnetts.net.layers.MaxPoolingLayer;
import deepnetts.net.layers.OutputLayer;
import deepnetts.net.layers.SoftmaxOutputLayer;
import deepnetts.net.loss.BinaryCrossEntropyLoss;
import deepnetts.net.loss.CrossEntropyLoss;
import deepnetts.net.loss.LossFunction;
import deepnetts.net.loss.LossType;
import deepnetts.net.loss.MeanSquaredErrorLoss;
import deepnetts.net.train.BackpropagationTrainer;
import deepnetts.util.DeepNettsException;
import deepnetts.util.RandomGenerator;
import deepnetts.tensor.TensorBase;
import java.io.Serializable;
import java.lang.reflect.InvocationTargetException;
import java.util.ArrayList;
import java.util.List;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * A convolutional network, for images. Convolutional layers find small
 * patterns such as edges, max pooling layers shrink the result, and fully
 * connected layers at the end make the decision.
 *
 * <pre>{@code
 * ConvolutionalNetwork net = ConvolutionalNetwork.builder()
 *         .addInputLayer(28, 28, 1)          // 28 x 28, 1 channel
 *         .addConvolutionalLayer(8, 3)       // 8 filters, 3 x 3
 *         .addMaxPoolingLayer(2, 2)          // 28 x 28 -> 14 x 14
 *         .addFullyConnectedLayer(32)
 *         .addOutputLayer(10, ActivationType.SOFTMAX)
 *         .lossFunction(LossType.CROSS_ENTROPY)
 *         .build();
 * TensorBase probabilities = net.predict(image); // Tensor3D (1, 28, 28)
 * }</pre>
 *
 * <p>Between the last convolutional or pooling layer and the first fully
 * connected layer, {@code build()} adds a
 * {@link deepnetts.net.layers.FlattenLayer}, which turns the feature maps
 * into one list of numbers. So {@link #getLayers()} has one more layer
 * than you added.
 *
 * @apiNote Put a fully connected layer before the output layer. A softmax
 * output layer directly after a convolutional or pooling layer makes
 * {@code build()} throw {@code NullPointerException}.
 *
 * @see <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#convolutional-neural-network">Developer guide:
 *      convolutional neural network</a>
 * @see <a href="https://www.deepnetts.com/cookbook/lectures/06-convolutional-neural-networks/">Lecture
 *      6: convolutional neural networks</a>
 * @since 4.0.0
 */
public class ConvolutionalNetwork extends NeuralNetwork<BackpropagationTrainer> implements Serializable {

    private static final long serialVersionUID = 7311052836990578126L;

    /**
     * Creates an empty network. Use {@link #builder()}.
     */
    private ConvolutionalNetwork() {
        super();
        setTrainer(new BackpropagationTrainer(this));
    }

    // override set input to apply image preprocessing
    /**
     * Applies the {@linkplain #setPreprocessing preprocessing}, if any, then
     * does the same as {@link NeuralNetwork#setInput(TensorBase)}.
     *
     * @implNote The preprocessing changes the given tensor in place, like the
     * normalizer.
     *
     * @param input the image, a {@code Tensor3D} of shape
     *        {@code (channels, height, width)}
     */
    @Override
    public void setInput(TensorBase input) {
        if (getPreprocessing() != null) {
            getPreprocessing().apply(input); // do this only in inference mode! i to ne iz ide nego kad ucitava sliku spolja za buffered imagr! Image set vec sve uradi sto treba
        }
        super.setInput(input);
    }

    /**
     * Returns a new builder, the only way to create this network.
     *
     * @return a new builder
     */
    public static ConvolutionalNetwork.Builder builder() {
        return new Builder();
    }

    /**
     * Adds layers in order and creates a {@link ConvolutionalNetwork}.
     *
     * <p>Call the methods in this order: {@code addInputLayer}, the
     * convolutional and pooling layers, the fully connected layers,
     * {@code addOutputLayer}, {@code lossFunction}, then {@code build}. Each
     * method returns this builder.
     *
     * <p>Layers added without an activation get {@code RELU}. Sizes follow the
     * layers: a convolutional layer keeps the width and height (with stride
     * 1), and a pooling layer divides them by its stride.
     */
    public static class Builder {

        private final ConvolutionalNetwork neuralNet = new ConvolutionalNetwork();

        private ActivationType defaultActivationType = ActivationType.RELU;
        private Class<CrossEntropyLoss> defaultLossFunction = CrossEntropyLoss.class;
        private boolean setDefaultActivation = false;

        /**
         * Adds the input layer for color images with 3 channels (red, green,
         * blue). It must be the first layer.
         *
         * @param width the image width in pixels
         * @param height the image height in pixels
         * @return this builder
         */
        public Builder addInputLayer(int width, int height) {
            InputLayer inLayer = new InputLayer(3, width, height);
            neuralNet.setInputLayer(inLayer);
            neuralNet.addLayer(inLayer);

            return this;
        }

        /**
         * Adds the input layer for images, one at a time. It must be the first
         * layer; this method does not check that.
         *
         * @param width the image width in pixels
         * @param height the image height in pixels
         * @param channels the number of channels: 1 for grayscale, 3 for color
         * @return this builder
         */
        public Builder addInputLayer(int width, int height, int channels) {
            InputLayer inLayer = new InputLayer(channels, width, height);
            neuralNet.setInputLayer(inLayer);
            neuralNet.addLayer(inLayer);

            return this;
        }

        /**
         * Adds the input layer for a batch of images. It must be the first
         * layer.
         *
         * @param batchSize the number of images in a batch
         * @param width the image width in pixels
         * @param height the image height in pixels
         * @param channels the number of channels: 1 for grayscale, 3 for color
         * @return this builder
         */
        public Builder addInputLayer(int batchSize, int width, int height, int channels) {
            InputLayer inLayer = new InputLayer(batchSize, channels, width, height);
            neuralNet.setInputLayer(inLayer);
            neuralNet.addLayer(inLayer);

            return this;
        }

        /**
         * Adds a fully connected layer. The activation is the builder's
         * default, {@code RELU}.
         *
         * @param layerWidth the number of neurons
         * @return this builder
         */
        public Builder addFullyConnectedLayer(int layerWidth) {
            FullyConnectedLayer layer = new FullyConnectedLayer(layerWidth, defaultActivationType); // ovde staviti defaultActivationType
            neuralNet.addLayer(layer);
            return this;
        }

        /**
         * Adds a fully connected layer with the given activation.
         *
         * @param layerWidth the number of neurons
         * @param activationType the activation function
         * @return this builder
         */
        public Builder addFullyConnectedLayer(int layerWidth, ActivationType activationType) {
            FullyConnectedLayer layer = new FullyConnectedLayer(layerWidth, activationType);
            neuralNet.addLayer(layer);
            return this;
        }

        /**
         * Adds an output layer of the given class, created with its
         * {@code (int)} constructor. It must be the last layer.
         *
         * <p>{@code OutputLayer.class} gives a {@code SIGMOID} output. Prefer
         * {@link #addOutputLayer(int, ActivationType)}, which is explicit.
         *
         * @implNote If the class cannot be created, the error is only logged,
         * and the network has no output layer.
         *
         * @param layerWidth the number of outputs
         * @param clazz the output layer class, such as
         *        {@code SoftmaxOutputLayer.class}
         * @return this builder
         */
        public Builder addOutputLayer(int layerWidth, Class<? extends OutputLayer> clazz) { // ActivationType.SOFTMAX
            try {
                OutputLayer outputLayer = clazz.getDeclaredConstructor(Integer.TYPE).newInstance(layerWidth);
                neuralNet.addLayer(outputLayer);
                neuralNet.setOutputLayer(outputLayer);
            } catch (InstantiationException | IllegalAccessException | NoSuchMethodException | SecurityException | IllegalArgumentException | InvocationTargetException ex) {
                Logger.getLogger(ConvolutionalNetwork.class.getName()).log(Level.SEVERE, null, ex);
            }

            return this;
        }

        /**
         * Adds the output layer. It must be the last layer. With {@code
         * SOFTMAX} it is a {@link SoftmaxOutputLayer}.
         *
         * @param layerWidth the number of outputs: the number of classes, or 1
         *        for a yes-or-no answer
         * @param activationType {@code SOFTMAX} for one of several classes,
         *        {@code SIGMOID} for yes or no
         * @return this builder
         */
        public Builder addOutputLayer(int layerWidth, ActivationType activationType) {
            OutputLayer outputLayer = null;
            if (activationType.equals(ActivationType.SOFTMAX)) {
                outputLayer = new SoftmaxOutputLayer(layerWidth);
            } else {
                outputLayer = new OutputLayer(layerWidth, activationType);
                //outputLayer.setActivationType(activationType);
            }

            neuralNet.setOutputLayer(outputLayer);
            neuralNet.addLayer(outputLayer);

            return this;
        }

        /**
         * Adds a convolutional layer with 3 x 3 filters. The activation is the
         * builder's default, {@code RELU}.
         *
         * @param channelNum the number of filters, which is the number of
         *        feature maps this layer outputs
         * @return this builder
         */
        public Builder addConvolutionalLayer(int channelNum) {
            ConvolutionalLayer convolutionalLayer = new ConvolutionalLayer(channelNum, Filters.ofSize(3), defaultActivationType);
            neuralNet.addLayer(convolutionalLayer);
            return this;
        }

        /**
         * Adds a convolutional layer with 3 x 3 filters.
         *
         * @param channelNum the number of filters, which is the number of
         *        feature maps this layer outputs
         * @param activationType the activation function
         * @return this builder
         */
        public Builder addConvolutionalLayer(int channelNum, ActivationType activationType) {
            ConvolutionalLayer convolutionalLayer = new ConvolutionalLayer(channelNum, Filters.ofSize(3), activationType);
            neuralNet.addLayer(convolutionalLayer);
            return this;
        }

        /**
         * Adds a convolutional layer with square filters. The activation is the
         * builder's default, {@code RELU}.
         *
         * @param channelNum the number of filters, which is the number of
         *        feature maps this layer outputs
         * @param filterSize the width and height of each filter; use an odd
         *        number
         * @return this builder
         */
        public Builder addConvolutionalLayer(int channelNum, int filterSize) {
            ConvolutionalLayer convolutionalLayer = new ConvolutionalLayer(channelNum, Filters.ofSize(filterSize), defaultActivationType);
            neuralNet.addLayer(convolutionalLayer);
            return this;
        }

        /**
         * Adds a convolutional layer with square filters.
         *
         * @param channelNum the number of filters, which is the number of
         *        feature maps this layer outputs
         * @param filterSize the width and height of each filter; use an odd
         *        number
         * @param activationType the activation function
         * @return this builder
         */
        public Builder addConvolutionalLayer(int channelNum, int filterSize, ActivationType activationType) {
            ConvolutionalLayer convolutionalLayer = new ConvolutionalLayer(channelNum, Filters.ofSize(filterSize), activationType);
            neuralNet.addLayer(convolutionalLayer);
            return this;
        }

        /**
         * Adds a convolutional layer. The activation is the builder's default,
         * {@code RELU}.
         *
         * @param channelNum the number of filters, which is the number of
         *        feature maps this layer outputs
         * @param filterWidth the width of each filter
         * @param filterHeight the height of each filter
         * @return this builder
         */
        public Builder addConvolutionalLayer(int channelNum, int filterWidth, int filterHeight) {
            ConvolutionalLayer convolutionalLayer = new ConvolutionalLayer(channelNum, Filters.ofSize(filterWidth, filterHeight), defaultActivationType);
            neuralNet.addLayer(convolutionalLayer);
            return this;
        }

        /**
         * Adds a convolutional layer. The activation is the builder's default,
         * {@code RELU}.
         *
         * @param channelNum the number of filters, which is the number of
         *        feature maps this layer outputs
         * @param filter the filter size and stride
         * @return this builder
         */
        public Builder addConvolutionalLayer(int channelNum, Filter filter) {
            ConvolutionalLayer convolutionalLayer = new ConvolutionalLayer(channelNum, filter, defaultActivationType);
            neuralNet.addLayer(convolutionalLayer);
            return this;
        }

        /**
         * Adds a convolutional layer. The activation is the builder's default,
         * {@code RELU}.
         *
         * @param channelNum the number of filters, which is the number of
         *        feature maps this layer outputs
         * @param filterWidth the width of each filter
         * @param filterHeight the height of each filter
         * @param stride how many pixels each filter moves per step
         * @return this builder
         */
        public Builder addConvolutionalLayer(int channelNum, int filterWidth, int filterHeight, int stride) {
            ConvolutionalLayer convolutionalLayer = new ConvolutionalLayer(channelNum, filterWidth, filterHeight, stride, defaultActivationType);
            neuralNet.addLayer(convolutionalLayer);
            return this;
        }

        /**
         * Adds a convolutional layer.
         *
         * @param channelNum the number of filters, which is the number of
         *        feature maps this layer outputs
         * @param filter the filter size and stride
         * @param activationType the activation function
         * @return this builder
         */
        public Builder addConvolutionalLayer(int channelNum, Filter filter, ActivationType activationType) {
            ConvolutionalLayer convolutionalLayer = new ConvolutionalLayer(channelNum, filter, activationType);
            neuralNet.addLayer(convolutionalLayer);
            return this;
        }

        /**
         * Adds a convolutional layer.
         *
         * @param channelNum the number of filters, which is the number of
         *        feature maps this layer outputs
         * @param filterWidth the width of each filter
         * @param filterHeight the height of each filter
         * @param stride how many pixels each filter moves per step
         * @param activationType the activation function
         * @return this builder
         */
        public Builder addConvolutionalLayer(int channelNum, int filterWidth, int filterHeight, int stride, ActivationType activationType) {
            ConvolutionalLayer convolutionalLayer = new ConvolutionalLayer(channelNum, filterWidth, filterHeight, stride, activationType);
            neuralNet.addLayer(convolutionalLayer);
            return this;
        }

        /**
         * Adds a max pooling layer with square windows.
         *
         * @param filterSize the width and height of each window
         * @param stride how many pixels the window moves per step; 2 halves the
         *        width and height
         * @return this builder
         */
        public Builder addMaxPoolingLayer(int filterSize, int stride) {
            MaxPoolingLayer poolingLayer = new MaxPoolingLayer(filterSize, filterSize, stride);
            neuralNet.addLayer(poolingLayer);
            return this;
        }

        /**
         * Adds a max pooling layer with square windows that don't overlap (the
         * stride is the window size).
         *
         * @param filterSize the width and height of each window
         * @return this builder
         */
        public Builder addMaxPoolingLayer(int filterSize) {
            MaxPoolingLayer poolingLayer = new MaxPoolingLayer(Filters.ofSize(filterSize).stride(filterSize));
            neuralNet.addLayer(poolingLayer);
            return this;
        }

        /**
         * Adds a max pooling layer.
         *
         * @param filterWidth the width of each window
         * @param filterHeight the height of each window
         * @param stride how many pixels the window moves per step
         * @return this builder
         */
        public Builder addMaxPoolingLayer(int filterWidth, int filterHeight, int stride) {
            MaxPoolingLayer poolingLayer = new MaxPoolingLayer(filterWidth, filterHeight, stride);
            neuralNet.addLayer(poolingLayer);
            return this;
        }

        /**
         * Adds a max pooling layer.
         *
         * @param filter the window size and stride
         * @return this builder
         */
        public Builder addMaxPoolingLayer(Filter filter) {
            MaxPoolingLayer poolingLayer = new MaxPoolingLayer(filter);
            neuralNet.addLayer(poolingLayer);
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
            neuralNet.addLayer(layer);
            return this;
        }

        /**
         * Adds the given layer, such as a layer you wrote yourself.
         *
         * @param layer the layer
         * @return this builder
         */
        public Builder addLayer(AbstractLayer layer) {
            neuralNet.addLayer(layer);
            return this;
        }

        /**
         * Sets the activation of every layer between the input and output
         * layers, when {@code build()} is called.
         *
         * @apiNote This overrides the activations given explicitly to
         * {@code addConvolutionalLayer} or {@code addFullyConnectedLayer},
         * unlike {@link FeedForwardNetwork.Builder#hiddenActivationFunction}.
         *
         * @param activationType the activation function
         * @return this builder
         */
        public Builder hiddenActivationFunction(ActivationType activationType) {
            this.defaultActivationType = activationType;
            setDefaultActivation = true;
            return this;
        }

//        public Builder lossFunction(Class<? extends LossFunction> clazz) {
//            try {
//                LossFunction loss = clazz.getDeclaredConstructor(NeuralNetwork.class).newInstance(neuralNet); // FIX!!!
//                neuralNet.setLossFunction(loss);
//            } catch (NoSuchMethodException | SecurityException | InstantiationException | IllegalAccessException | IllegalArgumentException | InvocationTargetException ex) {
//                Logger.getLogger(ConvolutionalNetwork.class.getName()).log(Level.SEVERE, null, ex);
//            }
//
//            return this;
//        }
        /**
         * Sets the loss function. Call it after
         * {@link #addOutputLayer(int, ActivationType)}. If it is never called,
         * {@code build()} uses {@code CROSS_ENTROPY}.
         *
         * @param lossType the kind of loss
         * @return this builder
         * @throws DeepNettsException if the loss is {@code CROSS_ENTROPY},
         *        there
         *         is one output, and its activation is not {@code SIGMOID}
         * @throws NullPointerException if no output layer was added yet
         */
        public Builder lossFunction(LossType lossType) {
            LossFunction loss = null;
            switch (lossType) {
                case MEAN_SQUARED_ERROR:
                    loss = new MeanSquaredErrorLoss(neuralNet);
                    break;
                case CROSS_ENTROPY:
                    if (neuralNet.getOutputLayer().getWidth() == 1) {
                        if (neuralNet.getOutputLayer().getActivationType() != ActivationType.SIGMOID) {
                            throw new DeepNettsException("Illegal combination of activation and loss functions (Sigmoid activation must be used with Cross Entropy Loss)");
                        }
                        loss = new BinaryCrossEntropyLoss(neuralNet);
                    } else {
                        // a sta ako je regresija ovaj uslov ne treba mada gore je case ce * iz nekog razloga sam zakomentarisao
                        //if (neuralNet.getOutputLayer().getActivationType() != ActivationType.SOFTMAX )
                        //   throw new DeepNettsException("Illegal combination of activation and loss functions (Softmax activation must be used with Cross Entropy Loss)");
                        loss = new CrossEntropyLoss(neuralNet);
                    }
                    break;
            }
            neuralNet.setLossFunction(loss);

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
         * Connects the layers, adds a flatten layer before the first fully
         * connected layer, creates the weights and returns the network. Sets
         * the loss to {@code CROSS_ENTROPY} if none was set.
         *
         * @return the network
         * @throws DeepNettsException if no loss was set and the network has one
         *         output whose activation is not {@code SIGMOID}; for
         *        regression,
         *         set {@code MEAN_SQUARED_ERROR} before calling this method
         */
        public ConvolutionalNetwork build() {
            // connect and init layers, weights, etc.
            AbstractLayer prevLayer = null;

            for (int i = 0; i < neuralNet.getLayers().size(); i++) {
                AbstractLayer currentLayer = neuralNet.getLayers().get(i);
                currentLayer.setNetworkType(NetworkType.CONVOLUTIONAL);
               // currentLayer.setCudaHandles(neuralNet.cudaHandles); // da li i za InputLayer? nije potrebna ali ne smeta
                 if (setDefaultActivation && !(currentLayer instanceof InputLayer) && !(currentLayer instanceof OutputLayer)) { // ne za izlazni layer
                     // on uvek setuje default actvation type to b trebalo popraviti
                    currentLayer.setActivationType(defaultActivationType); // ali ovo ne treba ovako!!! ako je vec nesto setovano onda nemoj to d agazis
                }

                // ako je ovde fc layer a prethodni je conv ili maxpooling ubaci i jedan Flatten Layer automatski, to je implementacioni detalj i on i ne mora da se vidi, sakrij ga 
                if (currentLayer instanceof FullyConnectedLayer && (prevLayer instanceof MaxPoolingLayer || prevLayer instanceof ConvolutionalLayer)) {
                    // autmatski ubaci flatten izmedju fc i conv/maxpool layera
                    AbstractLayer flattenLayer = new FlattenLayer(); // add flatten layer
                    neuralNet.getLayers().add(i, flattenLayer);
                    flattenLayer.setPrevLayer(prevLayer);
                    prevLayer.setNextlayer(flattenLayer);
                    prevLayer = flattenLayer;
                } else {
                    currentLayer.setPrevLayer(prevLayer);
                    if (prevLayer != null) { // prevLayer je null samo za input layer
                        prevLayer.setNextlayer(currentLayer);
                    }
                    prevLayer = currentLayer; // current layer becomes prev layer in next iteration
                }
            }

            // init all layers
            for (AbstractLayer layer : neuralNet.getLayers()) {
                if (DeepNetts.getInstance().useCuda()) {
           //         layer.setCudaHandles(neuralNet.cudaHandles); // if use cuda
                }
                if (DeepNetts.getInstance().isMultithreaded()) {
                    layer.setThreadPool(neuralNet.threadPool);
                }
                layer.init();

            }
            neuralNet.setThreadsBySize(false);
            // neuralNet.getLayers().forEach( layer -> layer.init() );

            // if loss is not set use default loss function
            if (neuralNet.getLossFunction() == null) {
                Builder.this.lossFunction(LossType.CROSS_ENTROPY);//defaultLossFunction
            }

            return neuralNet;
        }
    }

    /**
     * Returns the weights of every layer, in layer order. For convolutional
     * layers these are the filters.
     *
     * @return a new list with one entry per layer; the entries are the
     *         layers' own tensors, and {@code null} for layers without
     *         weights, such as max pooling
     */
    public List<TensorBase> getWeights() {
        List<TensorBase> weightsList = new ArrayList();
        for (AbstractLayer layer : getLayers()) {
            if (layer instanceof ConvolutionalLayer) {
                TensorBase filters = ((ConvolutionalLayer) layer).getFilters();
                weightsList.add(filters);
            } else {
                weightsList.add(layer.getWeights());
            }
        }
        return weightsList;
    }

    /**
     * Sets the weights of the convolutional, fully connected and output
     * layers from text, one entry per layer with weights, in layer order.
     *
     * @implNote For convolutional layers this uses
     * {@link ConvolutionalLayer#setFilters(String)}, which currently reads
     * only one filter and then fails.
     *
     * @param weights the weights of each layer as comma-separated numbers
     */
    public void setWeights(List<String> weights) {
        int weightsIdx = 0;

        for (int layerIdx = 1; layerIdx < getLayers().size(); layerIdx++) {
            AbstractLayer layer = getLayers().get(layerIdx);
            if (layer instanceof ConvolutionalLayer) {
                ((ConvolutionalLayer) layer).setFilters(weights.get(weightsIdx));
                weightsIdx++;
            } else if (layer instanceof FullyConnectedLayer || layer instanceof OutputLayer) {
                layer.setWeights(weights.get(weightsIdx));
                weightsIdx++;
            }
        }
    }

    /**
     * Returns the weight changes from the last backward pass, one entry per
     * layer. Useful for debugging.
     *
     * @return a new list of the layers' own tensors
     */
    public List<TensorBase> getDeltaWeights() {
        List<TensorBase> weightsList = new ArrayList();
        for (AbstractLayer layer : getLayers()) {
            weightsList.add(layer.getDeltaWeights());
        }
        return weightsList;
    }

    /**
     * Returns the outputs of every layer from the last forward pass. Useful
     * for debugging, for example to look at feature maps.
     *
     * @return a new list of the layers' own tensors
     */
    public List<TensorBase> getLayersOutputs() {
        List<TensorBase> outputsList = new ArrayList();
        for (AbstractLayer layer : getLayers()) {
            outputsList.add(layer.getOutputs());
        }
        return outputsList;
    }
    
    /**
     * Returns the gradients of every layer from the last backward pass.
     * Useful for debugging.
     *
     * @return a new list of the layers' own tensors
     */
    public List<TensorBase> getLayersGradients() {
        List<TensorBase> outputsList = new ArrayList();
        for (AbstractLayer layer : getLayers()) {
            outputsList.add(layer.getGradients());
        }
        return outputsList;
    }    

}
