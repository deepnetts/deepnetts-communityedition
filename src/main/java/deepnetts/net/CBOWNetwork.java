package deepnetts.net;

import deepnetts.core.DeepNetts;
import deepnetts.net.layers.*;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.loss.*;
import deepnetts.net.train.BackpropagationTrainer;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.TensorBase;
//import deepnetts.tokenizers.Tokenizer;
import deepnetts.util.DeepNettsException;
import deepnetts.util.RandomGenerator;

/**
 * Experimental: a CBOW (continuous bag of words) network, which learns
 * <a href="https://www.deepnetts.com/cookbook/glossary/#embedding">word embeddings</a>, one vector of numbers per
 * word, by predicting a word from the words around it, as in <a href="https://www.deepnetts.com/cookbook/glossary/#word2vec">word2vec</a>.
 *
 * <p>Words are given as numbers, their positions in the vocabulary. The
 * input is a {@code Tensor2D} with one column per sample: the numbers of the
 * context words, one per row. The output is a softmax over the whole
 * vocabulary, one column per sample. After training, the embeddings are the
 * weights of the {@link deepnetts.net.layers.CBOWEmbeddingLayer}, one row per
 * word.
 *
 * <pre>{@code
 * CBOWNetwork net = CBOWNetwork.builder()
 *         .addInputLayer(4, 32)            // 4 context words, 32 per batch
 *         .addCBOWEmbeddingLayer(1000, 50) // 1000 words, 50 numbers each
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
public class CBOWNetwork extends NeuralNetwork<BackpropagationTrainer>{
    private transient TensorBase inputTensor;

    /**
     * Creates an empty network. Use {@link #builder()}.
     */
    private CBOWNetwork() {
        super();
        this.setTrainer(new BackpropagationTrainer(this));
    }

    /**
     * Adds layers in order and creates a {@link CBOWNetwork}: the input
     * layer, the embedding layer, optionally fully connected layers, the
     * output layer and the loss function. Each method returns this builder.
     */
    public static class Builder {

        private final CBOWNetwork network = new CBOWNetwork();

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
        public CBOWNetwork.Builder addInputLayer(int layerWidth) {
            if (!this.network.getLayers().isEmpty()) {
                throw new DeepNettsException("Input layer must be the first layer in the network!");
            }
            InputLayer inLayer = new InputLayer(layerWidth);
            this.network.addLayer(inLayer);
            this.network.setInputLayer(inLayer);
            this.network.inputTensor = new Tensor1D(layerWidth);

            return this;
        }


//        public CBOWNetwork.Builder addTokenizer(Tokenizer tokenizer) {
//            this.network.tokenzier = tokenizer;
//            return this;
//        }


        /**
         * Adds the input layer for a batch of samples. It must be the first
         * layer.
         *
         * @param layerWidth the number of words per sample: the context
         *        size
         * @param batchSize the number of samples in a batch
         * @return this builder
         * @throws DeepNettsException if a layer was already added
         */
        public CBOWNetwork.Builder addInputLayer(int layerWidth, int batchSize) {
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
        public CBOWNetwork.Builder addCBOWEmbeddingLayer(int vocabSize, int embeddingDim) {
            CBOWEmbeddingLayer cbowEmbeddingLayer = new CBOWEmbeddingLayer(vocabSize, embeddingDim);
            this.network.addLayer(cbowEmbeddingLayer);

            return this;
        }


        /**
         * Adds a fully connected layer.
         *
         * @param layerWidth the number of neurons
         * @param activationType the activation function
         * @return this builder
         */
        public CBOWNetwork.Builder addFullyConnectedLayer(int layerWidth, ActivationType activationType) {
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
        public CBOWNetwork.Builder addDropoutLayer(float rate) {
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
        public CBOWNetwork.Builder addOutputLayer(int width, ActivationType activationType) {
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
        public CBOWNetwork.Builder lossFunction(LossType lossType) {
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
        public CBOWNetwork.Builder randomSeed(long seed) {
            RandomGenerator.getDefault().initSeed(seed);
            return this;
        }


        /**
         * Connects the layers, creates their weights and returns the network.
         *
         * @return the network
         */
        public CBOWNetwork build() {

            AbstractLayer prevLayer = null;

            for (int i = 0; i < this.network.getLayers().size(); i++) {
                AbstractLayer layer = this.network.getLayers().get(i);
                layer.setPrevLayer(prevLayer);
                layer.setNetworkType(NetworkType.CBOW);
                if (prevLayer != null) {
                    prevLayer.setNextlayer(layer);
                }
                prevLayer = layer;
            }

            // init internal layer structures (weights, outputs, deltas etc. for each layer)
            for (AbstractLayer layer : this.network.getLayers()) {
                if (DeepNetts.getInstance().useCuda()) {
                    //layer.setCudaHandles(network.cudaHandles); // if use cuda                    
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
    public static CBOWNetwork.Builder builder(){
        return new CBOWNetwork.Builder();
    }
}
