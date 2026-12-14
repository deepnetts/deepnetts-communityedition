package deepnetts.net.layers;

import deepnetts.core.DeepNetts;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.weights.RandomWeights;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.TensorBase;
import deepnetts.tensor.Tensors;
import deepnetts.util.DeepNettsException;

import java.util.logging.Logger;

// CBOW Embedding Layer based on Word2Vec
/**
 * The embedding layer of a word2vec CBOW (continuous bag of words) network:
 * it adds up the vectors of the context words of each sample, so that the
 * next layers can predict the word in the middle.
 *
 * <p>The input comes from an {@link InputLayer} created with
 * {@code (sequenceLength, batchSize)}: a {@code Tensor2D} of token ids,
 * one column per sample. Each id must be a whole number from 0 to
 * {@code vocabSize - 1}. The weights have one row per token: row {@code i}
 * is the learned vector of token {@code i}.
 *
 * <p>The output is a {@code Tensor2D} with {@code embeddingDim} rows and
 * one column per sample: the sum of the vectors of the sample's tokens.
 * After training, the weights are the word vectors.
 *
 * @see deepnetts.net.CBOWNetwork
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#word2vec">Word2Vec (glossary)</a>
 * @since 4.0.0
 */
public class CBOWEmbeddingLayer extends AbstractLayer<TensorBase, TensorBase, Tensor2D>{
    // Add serial field here

    /**
     * The number of different tokens.
     *
     * @serial
     */
    private int vocabSize;
    /**
     * The length of each token's vector.
     *
     * @serial
     */
    private int embeddingDim;

    private static final Logger LOG = Logger.getLogger(DeepNetts.class.getName());

    // weights = vocabSize x embeddingDim
    /**
     * Creates an embedding layer.
     *
     * @param vocabSize the number of different tokens
     * @param embeddingDim the length of each token's vector
     */
    public CBOWEmbeddingLayer(int vocabSize, int embeddingDim){
        super(ActivationType.LINEAR);
        this.vocabSize = vocabSize;
        this.embeddingDim = embeddingDim;
    }

    /**
     * Creates the weights, with random values from a normal distribution, and
     * the outputs, sized from the previous layer.
     *
     * @throws DeepNettsException if the previous layer is not an
     *         {@link InputLayer}
     */
    @Override
    public void init(){
        this.assertCorrectArchitectureConfig();
        this.inputs = prevLayer.getOutputs();

        int batchSize = prevLayer.batchSize;
        int sequenceLength = prevLayer.width;
        this.width = this.embeddingDim;
        this.initWeights(this.vocabSize, this.embeddingDim);
        this.initBuffers(batchSize, this.embeddingDim);
        this.initTransientFields();
    }


    /**
     * Looks up the vector of each input token, and writes the sum of the
     * vectors of each sample.
     */
    @Override
    public void forward(){
        this.forwardImpl.forward();
    }


    /**
     * Computes the weight changes for the vectors of the input tokens, from the
     * weights and deltas of the next layer. This layer computes no deltas,
     * because the input layer doesn't need them.
     */
    @Override
    public void backward(){
        this.zeroGrads(); // In PyTorch Optimizer Class zeros out the gradient
        this.backwardImpl.backward();
    }


    /**
     * Adds the computed changes to the weights, unless this layer is not
     * trainable.
     */
    @Override
    public void applyWeightChanges(){
        // This method performs weight update
        if (!isTrainable()) {
            return; // if layer is not trainable do not apply any changes
        }

        Tensors.copy(deltaWeights, prevDeltaWeights); // Not necessary for all optimizers I would say

        if (!DeepNetts.getInstance().useCuda()) {
            weights.add(deltaWeights);
        }
    }


    /**
     * Creates the forward and backward implementations.
     */
    @Override
    public void initTransientFields(){
        this.forwardImpl = new SingleThreadedForwardBatch();
        this.backwardImpl = new SingleThreadedBackwardBatch();
    }


    // Nested classes that implement Forward and Backward interfaces are used for running forward and backward methods
    // Abstract layer holds transient fields forward of type Forward and backward of type Backward which we need to initialize
    // I suggest renaming these to forwardEngine and backwardEngine or something similar because this is confusing at the moment
    // These could also be declared static classes
    private class SingleThreadedForwardBatch implements Forward {
        @Override
        public void forward(){
            int batchSize = inputs.shape().getDim(1);
            int contextLength = inputs.shape().getDim(0);

            Tensor2D inputs2d = (Tensor2D) inputs;
            Tensor2D outputs2d = (Tensor2D) outputs; // (embedding_dim, batch_size)
            outputs2d.fill(0f);
            // So this is CBOW style forward pass where all the word embedding vectors from the batch get collapsed into the one vector that carries the combined meaning
            // hence the BOW (bag of words in CBOW) while c stands for continuos because vector components are real numbers and not only 1s and 0s
            for(int i = 0; i < batchSize; i++){
                for(int j = 0; j < contextLength; j++){
                    int tokenId = (int) inputs2d.get(j, i);
                    for(int e = 0; e < embeddingDim; e++){
                        float featureValue = weights.get(tokenId, e);
                        outputs2d.add(featureValue, e, i);
                    }
                }
            }

            outputs = outputs2d;

        }
    }


    private class SingleThreadedBackwardBatch implements Backward {
        @Override
        public void backward(){
            // Error coming from the layer above this one
            // I do not think we shell store nextLayer.deltas as this will become inefficient
            // More inclined towards receiving that in backward function
            Tensor2D deltasNextLayer2d = (Tensor2D) nextLayer.deltas; // nextLayerWidth x batch_size
            Tensor2D nextLayerWeights = (Tensor2D) nextLayer.weights; // nextLayerWidth x embed_dim
            // deltas = W_next_layer^T @ deltas_next_layer = (embeddingDim x batch_size) but I will note save them since I do not need them for further use by other layers
            Tensor2D inputs2d = (Tensor2D) inputs;
            int sequenceLength = inputs2d.rows();
            int batchSize = inputs2d.cols();

            for(int i = 0; i < batchSize; i++) {
                for(int j = 0; j < sequenceLength; j++) {
                    int tokenId = (int) inputs2d.get(j, i);
                    for(int e = 0; e < embeddingDim; e++) {
                        int innerDim = nextLayerWeights.rows();
                        float grad = 0;
                        for(int k = 0; k < innerDim; k++) {
                            grad += nextLayerWeights.get(k, e) * deltasNextLayer2d.get(k, i);
                        }
                        gradients.add(grad, tokenId, e);
                        float dW = optimizer.calculateDeltaWeight(grad, tokenId, e); // This is problematic for Adam optimizer or actually any optimizer that uses any non linear FN
                        deltaWeights.add(dW, tokenId, e);
                    }
                    // We shall accumulate data over all of the tokens and than perform another pass to calculate weight update this includes also Embedding Layer and SkipGramEmbedding
                }
            }
        }
    }

    // For the purposes of weight initialization I will create a helper method that I will call inside init() method
    private void initWeights(int vocabSize, int embeddingDim){
        this.weights = new Tensor2D(vocabSize, embeddingDim);
        RandomWeights.normal(this.weights.getValues());
    }

    // I am encapsulating logic for checking the previous layer compatibility inside this method
    private void assertCorrectArchitectureConfig() throws DeepNettsException {
        boolean condition = !(this.prevLayer instanceof InputLayer);
        if (condition) {
            throw new DeepNettsException("Bad network architecture! CBOW Embedding Layer can only be connected only to Input Layer where Input Layer is the one preceding it!");
        }
    }

    // Inside this helper method I will initialize all of the buffers needed for BP and FP
    private void initBuffers(int batchSize, int embeddingDim){
        this.outputs = new Tensor2D(embeddingDim, batchSize);
        this.gradients = new Tensor2D(this.vocabSize, this.embeddingDim); // Are these zero initialized? I do not thinks so
        this.deltaWeights = new Tensor2D(this.vocabSize, this.embeddingDim); // This is the net amount of change to be applied to weights (-lambda * gradients)
        this.prevDeltaWeights = new Tensor2D(this.vocabSize, this.embeddingDim); // I guess this is used for certain type of optimizers and it does not seem like it is always needed so this can be unnecessary allocation
        this.prevDeltaWeights.fill(0);
    }

    private void zeroGrads(){
        this.gradients.fill(0);
        this.deltaWeights.fill(0);
    }

    /**
     * Sets the number of different tokens. Call it before {@link #init()}.
     * 
     * @param vocabSize the number of different tokens
     */
    public void setVocabSize(int vocabSize){
        this.vocabSize = vocabSize;
    }

    /**
     * Sets the length of each token's vector. Call it before {@link #init()}.
     * 
     * @param embeddingDim the length of each vector
     */
    public void setEmbeddingDim(int embeddingDim) {
        this.embeddingDim = embeddingDim;
    }

    /**
     * Returns the number of different tokens.
     * 
     * @return the vocabulary size
     */
    public int getVocabSize(){
        return this.vocabSize;
    }

    /**
     * Returns the length of each token's vector.
     * 
     * @return the embedding dimension
     */
    public int getEmbeddingDim(){
        return this.embeddingDim;
    }

    /**
     * Returns a description of this layer, such as
     * {@code CBOW Embedding Layer { vocab size:5000 embedding dimension:100}}.
     * 
     * @return a description of this layer
     */
    @Override
    public String toString() {
        return "CBOW Embedding Layer { vocab size:" + this.vocabSize + " embedding dimension:" + this.embeddingDim + "}";
    }
}


