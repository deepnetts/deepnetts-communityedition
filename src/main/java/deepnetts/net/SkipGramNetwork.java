package deepnetts.net;

import deepnetts.core.DeepNetts;
import deepnetts.net.layers.*;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.loss.*;
import deepnetts.net.train.BackpropagationTrainer;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.TensorBase;
import deepnetts.util.DeepNettsException;
import deepnetts.util.RandomGenerator;

/**
 * Experimental: a skip-gram network, which learns
 * <a href="https://www.deepnetts.com/cookbook/glossary/#embedding">word embeddings</a>, one vector of numbers per
 * word, by predicting the words around a word from that word, as in <a href="https://www.deepnetts.com/cookbook/glossary/#word2vec">word2vec</a>.
 *
 * <p>Words are given as numbers, their positions in the vocabulary. The
 * input is a {@code Tensor2D} with one column per sample: the number of one
 * word, in one row. The output is a softmax over the whole vocabulary, one
 * column per sample. After training, the embeddings are the weights of the
 * {@link deepnetts.net.layers.SkipGramEmbeddingLayer}, one row per word.
 *
 * <pre>{@code
 * SkipGramNetwork net = SkipGramNetwork.builder()
 *         .addInputLayer(1, 32)            // 1 word, 32 per batch
 *         .addSkipGramEmbeddingLayer(1000, 50) // 1000 words, 50 numbers each
 *         .addOutputLayer(1000, ActivationType.SOFTMAX)
 *         .lossFunction(LossType.CROSS_ENTROPY)
 *         .build();
 * }</pre>
 *
 * @apiNote Use a batch input layer, {@code addInputLayer(width,
 * batchSize)}. With {@code addInputLayer(width)}, {@code build()} throws
 * {@code IllegalArgumentException}. No examples or tests in this version
 * use this class.
 *
 * @since 4.0.0
 */
public class SkipGramNetwork extends NeuralNetwork<BackpropagationTrainer>{
    private transient TensorBase inputTensor;

    /**
     * Creates an empty network. Use {@link #builder()}.
     */
    private SkipGramNetwork() {
        super();
        this.setTrainer(new BackpropagationTrainer(this));
    }

    /**
     * Adds layers in order and creates a {@link SkipGramNetwork}: the input
     * layer, the embedding layer, optionally fully connected layers, the
     * output layer and the loss function. Each method returns this builder.
     */
    public static class Builder {

        private final SkipGramNetwork network = new SkipGramNetwork();

        private ActivationType defaultActivationType = ActivationType.TANH;

        private boolean setDefaultActivation = false;

        /**
         * Adds the input layer for one sample at a time. It must be the first
         * layer.
         *
         * @apiNote The embedding layer needs a batch; use
         * {@link #addInputLayer(int, int)}.
         *
         * @param layerWidth the number of words per sample
         * @return this builder
         * @throws DeepNettsException if a layer was already added
         */
        public SkipGramNetwork.Builder addInputLayer(int layerWidth) {
            if (!this.network.getLayers().isEmpty()) {
                throw new DeepNettsException("Input layer must be the first layer in the network!");
            }
            InputLayer inLayer = new InputLayer(layerWidth);
            this.network.addLayer(inLayer);
            this.network.setInputLayer(inLayer);
            this.network.inputTensor = new Tensor1D(layerWidth);

            return this;
        }


        /**
         * Adds the input layer for a batch of samples. It must be the first
         * layer.
         *
         * @param layerWidth the number of words per sample: 1
         * @param batchSize the number of samples in a batch
         * @return this builder
         * @throws DeepNettsException if a layer was already added
         */
        public SkipGramNetwork.Builder addInputLayer(int layerWidth, int batchSize) {
            if (!this.network.getLayers().isEmpty()) {
                throw new DeepNettsException("Input layer must be the first layer in the network!");
            }
            InputLayer inLayer = new InputLayer(layerWidth, batchSize);
            this.network.addLayer(inLayer);
            this.network.setInputLayer(inLayer);
            this.network.inputTensor = new Tensor2D(layerWidth, batchSize);

            return this;
        }


        /**
         * Adds the embedding layer, which turns each word number into a vector.
         *
         * @param vocabSize the number of words in the vocabulary
         * @param embeddingDim the length of each word's vector
         * @return this builder
         */
        public SkipGramNetwork.Builder addSkipGramEmbeddingLayer(int vocabSize, int embeddingDim) {
            SkipGramEmbeddingLayer skipGramEmbeddingLayer = new SkipGramEmbeddingLayer(vocabSize, embeddingDim);
            this.network.addLayer(skipGramEmbeddingLayer);

            return this;
        }


        /**
         * Adds a fully connected layer.
         *
         * @param layerWidth the number of neurons
         * @param activationType the activation function
         * @return this builder
         */
        public SkipGramNetwork.Builder addFullyConnectedLayer(int layerWidth, ActivationType activationType) {
            FullyConnectedLayer layer = new FullyConnectedLayer(layerWidth, activationType);
            this.network.addLayer(layer);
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
        public SkipGramNetwork.Builder addDropoutLayer(float rate) {
            DropoutLayer layer = new DropoutLayer(rate);
            this.network.addLayer(layer);
            return this;
        }


        /**
         * Adds the output layer. It must be the last layer.
         *
         * @param width the vocabulary size
         * @param activationType {@code SOFTMAX}
         * @return this builder
         */
        public SkipGramNetwork.Builder addOutputLayer(int width, ActivationType activationType) {
            OutputLayer outputLayer = null;

            if (activationType.equals(ActivationType.SOFTMAX)) {
                outputLayer = new SoftmaxOutputLayer(width);
            } else {
                outputLayer = new OutputLayer(width, activationType);
            }

            this.network.setOutputLayer(outputLayer);
            this.network.addLayer(outputLayer);

            return this;
        }


        /**
         * Sets the loss function, normally {@code CROSS_ENTROPY}. Call it after
         * {@link #addOutputLayer(int, ActivationType)}.
         *
         * @param lossType the kind of loss
         * @return this builder
         * @throws NullPointerException if no output layer was added yet
         */
        public SkipGramNetwork.Builder lossFunction(LossType lossType) {
            LossFunction loss = null;

            switch (lossType) {
                case MEAN_SQUARED_ERROR:
                    loss = new MeanSquaredErrorLoss(this.network);
                    break;
                case CROSS_ENTROPY:
                    if (this.network.getOutputLayer().getWidth() == 1) {
                        loss = new BinaryCrossEntropyLoss(this.network);
                    } else {
                        loss = new CrossEntropyLoss(this.network);
                    }
                    break;
            }

            this.network.setLossFunction(loss);
            return this;
        }


        /**
         * Sets the global seed of the random numbers used to create the
         * weights.
         *
         * @param seed the seed
         * @return this builder
         */
        public SkipGramNetwork.Builder randomSeed(long seed) {
            RandomGenerator.getDefault().initSeed(seed);
            return this;
        }


        /**
         * Connects the layers, creates their weights and returns the network.
         *
         * @return the network
         */
        public SkipGramNetwork build() {

            AbstractLayer prevLayer = null;

            for (int i = 0; i < this.network.getLayers().size(); i++) {
                AbstractLayer layer = this.network.getLayers().get(i);
                layer.setPrevLayer(prevLayer);
                layer.setNetworkType(NetworkType.SKIPGRAM);
                if (prevLayer != null) {
                    prevLayer.setNextlayer(layer);
                }
                prevLayer = layer;
            }

            // init internal layer structures (weights, outputs, deltas etc. for each layer)
            for (AbstractLayer layer : this.network.getLayers()) {
                
                if (DeepNetts.getInstance().useCuda()) {
         //           layer.setCudaHandles(network.cudaHandles); // if use cuda                    
                }
                
                if (DeepNetts.getInstance().isMultithreaded()) {
                    layer.setThreadPool(network.threadPool);
                }
                layer.init();
            }
            this.network.setThreadsBySize(false);

            return this.network;
        }


    }

    /**
     * Returns a new builder, the only way to create this network.
     *
     * @return a new builder
     */
    public static SkipGramNetwork.Builder builder(){
        return new SkipGramNetwork.Builder();
    }
}