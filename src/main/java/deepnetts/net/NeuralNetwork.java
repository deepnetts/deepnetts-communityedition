package deepnetts.net;

import deepnetts.core.DeepNetts;
import deepnetts.eval.Evaluators;
import deepnetts.net.layers.AbstractLayer;
import deepnetts.net.layers.ConvolutionalLayer;
import deepnetts.net.layers.DropoutLayer;
import deepnetts.net.layers.FullyConnectedLayer;
import deepnetts.net.layers.InputLayer;
import deepnetts.net.layers.OutputLayer;
import deepnetts.net.loss.BinaryCrossEntropyLoss;
import deepnetts.net.loss.CrossEntropyLoss;
import deepnetts.net.loss.LossFunction;
import deepnetts.net.loss.LossType;
import deepnetts.net.loss.MeanSquaredErrorLoss;
import deepnetts.net.train.Trainer;
import deepnetts.net.train.TrainerProvider;
import deepnetts.tensor.TensorBase;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import javax.visrec.ml.data.DataSet;
import javax.visrec.ml.eval.EvaluationMetrics;
import deepnetts.data.norm.AbstractScaler;
import java.io.IOException;
import java.io.ObjectInputStream;
import deepnetts.data.MLDataItem;
import deepnetts.data.Preprocessing;
import deepnetts.eval.ClassificationMetrics;
import deepnetts.eval.RegressionMetrics;
import deepnetts.net.layers.SoftmaxOutputLayer;
import deepnetts.net.train.BackpropagationTrainer;
import deepnetts.tensor.Tensor;
import deepnetts.tensor.Tensor1D;
import deepnetts.util.DeepNettsThreadPool;
import deepnetts.util.FileIO;
import java.io.FileInputStream;
import java.lang.foreign.Arena;

/**
 * The base class of all networks: a list of layers, a loss function and a
 * trainer, with methods to train the network, use it and save it.
 *
 * <p>Use a subclass's builder to create a network, such as
 * {@link FeedForwardNetwork#builder()}. After that, the usual calls are:
 * <ul>
 *   <li>{@link #train(DataSet)} to learn from examples,
 *   <li>{@link #predict(TensorBase)} to compute the outputs for an input,
 *   <li>{@link #test(DataSet)} to measure how good the predictions are,
 *   <li>{@link #save(String)} and {@link #load(String, Class)} to keep a
 *       trained network.
 * </ul>
 *
 * <p>Making a prediction is a <a href="https://www.deepnetts.com/cookbook/glossary/#forward-propagation">forward
 * pass</a>: each layer computes its outputs from the previous layer's
 * outputs. Training adds a backward pass
 * (<a href="https://www.deepnetts.com/cookbook/glossary/#backpropagation">backpropagation</a>) that computes how
 * to change each weight, and then applies the changes.
 *
 * @apiNote A network is not thread-safe: every layer keeps its last
 * outputs, so two threads that call {@code predict} on the same network
 * overwrite each other's results. Use one network per thread.
 *
 * @param <T> the type of the trainer that trains this network
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#neural-network">Glossary: neural network</a>
 * @since 4.0.0
 */
public class NeuralNetwork<T extends Trainer> implements TrainerProvider<T>, Serializable, AutoCloseable  {

    private static final long serialVersionUID = 1L;

    /**
     * The algorithm that trains this network. It is saved with the network.
     *
     * @serial
     */
    private T trainer;

    /**
     * All layers in order, from the input layer (index 0) to the output layer
     * (the last index).
     *
     * @serial
     */
    private List<AbstractLayer> layers;

    /**
     * The loss function, or {@code null} if none was set.
     *
     * @serial
     */
    private LossFunction lossFunction;

    /**
     * The input layer, the first in {@link #layers}.
     *
     * @serial
     */
    private InputLayer inputLayer;

    /**
     * The output layer, the last in {@link #layers}, or {@code null} if none
     * was added.
     *
     * @serial
     */
    private OutputLayer outputLayer;

    /**
     * One label per output, or {@code null} if none were set.
     *
     * @serial
     */
    private String[] outputLabels;

    /**
     * Not used; kept so that saved networks still load.
     *
     * @serial
     */
    private TensorBase inputWrapper; // is this used anywhere? should be removed but not to break serialization

    /**
     * Preprocessing applied to each input by {@link ConvolutionalNetwork}, or
     * {@code null}.
     *
     * @serial
     */
    private Preprocessing<Tensor> preprocessing;

    /**
     * The scaler applied to each input, or {@code null}.
     *
     * @serial
     */
    private AbstractScaler normalizer;

    /**
     * The name of this network, or {@code null}.
     *
     * @serial
     */
    private String label;

    /**
     * The result of the last call to {@link #getL2RegSum()} or
     * {@link #getL1RegSum()}.
     *
     * @serial
     */
    private float regularizationSum = 0;

    /**
     * The thread pool that the layers share, or {@code null} with one thread.
     * It is created when the network is built and when a saved network is
     * loaded.
     */
    protected transient DeepNettsThreadPool threadPool;

    /**
     * Whether this network is training or making predictions.
     *
     * @serial
     */
    private Mode mode = Mode.INFERENCE;

    private transient Arena arena; // native memory for cuda
    
    /**
     * Creates a network with no layers. If
     * {@link DeepNetts#setMaxThreads(int)} was called with more than 1 thread,
     * it also creates the thread pool. Otherwise, whether the network needs one
     * is decided when its layers are known.
     */
    protected NeuralNetwork() {
        layers = new ArrayList();

        // if multi threaded is on 
        if (DeepNetts.getInstance().isMultithreaded()) {
            threadPool = new DeepNettsThreadPool();
        }

    }

    /**
     * Sets the input and computes the outputs of every layer (the forward
     * pass). Read the result with {@link #getOutputAsTensor()}.
     *
     * <p>If a {@linkplain #setNormalizer(AbstractScaler) normalizer} is set,
     * it scales {@code inputs} first.
     *
     * @implNote The normalizer scales the given tensor in place, so the
     * caller's tensor changes. Passing the same tensor again scales it again,
     * and so does training, which calls this method for every sample: with a
     * normalizer set, each epoch scales the training data once more.
     *
     * @param inputs the input; its shape must match the input layer;
     *        otherwise the result is unspecified
     */
    public void setInput(TensorBase inputs) {
        // trebalo bi koristiti ceo preprocessing pipeline ne samo normalizer
        if (normalizer != null) {
            normalizer.scaleInput(inputs); // if there is a normalizer apply it - only for production not needed during training
        }
        inputLayer.setInput(inputs);
        forward();
    }

    /**
     * Sets the input from an array and computes the outputs of every layer.
     *
     * @param inputs the inputs
     * @deprecated Use {@link #setInput(TensorBase)} or {@code predict}.
     */
    @Deprecated
    public void setInput(float[] inputs) {
        setInput(new Tensor1D(inputs));
    }

    /**
     * Returns the outputs of the output layer, as computed by the last forward
     * pass.
     *
     * @return the output layer's own array, which the next forward pass
     *         overwrites
     */
    public float[] getOutput() {
        return outputLayer.getOutputs().getValues();
    }

    /**
     * Returns the outputs of the output layer, as computed by the last forward
     * pass.
     *
     * @return the output layer's own tensor, which the next forward pass
     *         overwrites
     */
    public TensorBase getOutputAsTensor() {
        return outputLayer.getOutputs();
    }

    /**
     * Gives the output layer the errors for the current sample, the first
     * step of the backward pass. The trainer calls this method.
     *
     * @param outputErrors the output errors, predicted minus target, as
     *        returned by {@link LossFunction#addPatternError}
     */
    public void setOutputError(TensorBase outputErrors) {
        outputLayer.setOutputErrors(outputErrors);
    }

    /**
     * Trains this network on the given examples, using its trainer.
     *
     * <p>Set the training options on {@link #getTrainer()} first, such as the
     * number of epochs and the learning rate. Calling this method again
     * continues from the current weights.
     *
     * @apiNote After each epoch the trainer measures accuracy, which for more
     * than one class needs the class names: the data set's column names. A
     * {@code TabularDataSet} built in code has none, so call
     * {@code setColumnNames} on it first, or training throws
     * {@code IllegalArgumentException}. Data read with
     * {@code DataSets.readCsv} always has them.
     *
     * @param trainingSet the examples; each input and target must match the
     *        input and output layers
     */
    public void train(DataSet<? extends MLDataItem> trainingSet) {
        trainer.train(trainingSet);
    }

    /**
     * Returns this network's outputs for the given input. This is the method
     * to use a trained network.
     *
     * <p>For classification the outputs are scores, one per class; with a
     * softmax output layer they are probabilities that add up to 1.
     *
     * @param input the input; its shape must match the input layer;
     *        otherwise the result is unspecified
     * @return the output layer's own tensor, which the next prediction
     *         overwrites; copy it to keep it
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#prediction">Glossary: prediction</a>
     */
    public TensorBase predict(TensorBase input) {
        setInput(input);
        return getOutputAsTensor();
    }

    /**
     * Measures how good this network's predictions are on the given
     * examples.
     *
     * <p>With a cross-entropy loss the network is treated as a classifier and
     * this method returns {@link ClassificationMetrics}, such as accuracy.
     * Otherwise it returns {@link RegressionMetrics}, such as the mean squared
     * error.
     *
     * @param testSet examples that were not used for training
     * @return the evaluation metrics
     * @see Evaluators
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#evaluation">Glossary: evaluation</a>
     */
    public EvaluationMetrics test(DataSet<? extends MLDataItem> testSet) {
        // check the loss and output function and use the appropriate evaluatior
        if (getLossFunction() instanceof CrossEntropyLoss
                || getLossFunction() instanceof BinaryCrossEntropyLoss) {
            return Evaluators.evaluateClassifier(this, testSet);
        } else {
            return Evaluators.evaluateRegressor(this, testSet);
        }
    }

    /**
     * Adds each layer's computed weight changes to its weights. The trainer
     * calls this method after the backward pass.
     */
    public void applyWeightChanges() {
        layers.forEach((layer) -> layer.applyWeightChanges()); // this can be parellelized since all layers are allraedy calculated - each layer cann apply changes in its own thread
    }

    /**
     * Sets the rate of all dropout layers. If this network has none and the
     * rate is not 0, adds one after each fully connected layer first. The
     * trainer calls this method.
     *
     * @param rate the probability of dropping an output, or 0 for no dropout
     * @see deepnetts.net.train.BackpropagationTrainer#setDropout(float)
     */
    public void setDropout(float rate) {
        boolean hasDropout = layers.stream().anyMatch(layer -> layer instanceof DropoutLayer);
        if (!hasDropout && rate > 0) {
            for (int i = layers.size() - 2; i > 0; i--) { // from the end, because adding moves the layers after it
                if (layers.get(i) instanceof FullyConnectedLayer) {
                    addDropoutAfter(i, rate);
                }
            }
        }

        for (AbstractLayer layer : layers) {
            if (layer instanceof DropoutLayer) {
                ((DropoutLayer) layer).setDropout(rate);
            }
        }
    }

    private void addDropoutAfter(int i, float rate) {
        AbstractLayer layer = layers.get(i);
        AbstractLayer nextLayer = layer.getNextLayer();

        DropoutLayer dropoutLayer = new DropoutLayer(rate);
        dropoutLayer.setNetworkType(layer.getNetworkType());
        dropoutLayer.setPrevLayer(layer);
        dropoutLayer.setNextlayer(nextLayer);
        layer.setNextlayer(dropoutLayer);
        nextLayer.setPrevLayer(dropoutLayer);

        dropoutLayer.init();
        layers.add(i + 1, dropoutLayer);
    }

    /**
     * Computes the outputs of every layer after the input layer, in order (the
     * forward pass). The input must already be set.
     */
    protected void forward() {
        for (int i = 1; i < layers.size(); i++) {   // starts from 1 to skip input layer since it does not require any calculation
            layers.get(i).forward();
        }
    }

    /**
     * Computes the weight changes of every layer, from the output layer back
     * to the first hidden layer (the backward pass). The output errors must
     * already be set with {@link #setOutputError}.
     */
    public void backward() {
        // perfrom backward pass on all layers starting from last
        for (int i = layers.size() - 1; i > 0; i--) {
            layers.get(i).backward();
        }
    }

    /**
     * Adds a layer at the end of this network. Builders call this method.
     *
     * @param layer the layer to add
     */
    protected void addLayer(AbstractLayer layer) {
        layers.add(layer);
    }

    /**
     * Returns all layers in order, from the input layer to the output layer.
     *
     * @return the network's own list; changing it changes the network
     */
    public List<AbstractLayer> getLayers() {
        return layers;
    }

    /**
     * Returns the layer at the given position. The input layer is at
     * position 0.
     *
     * @param idx the position of the layer
     * @return the layer
     * @throws IndexOutOfBoundsException if there is no layer at {@code idx}
     */
    public AbstractLayer getLayerAt(int idx) {
        return layers.get(idx);
    }

    /**
     * Returns the input layer, the first layer of this network.
     *
     * @return the input layer
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#input-layer">Glossary: input layer</a>
     */
    public InputLayer getInputLayer() {
        return inputLayer;
    }

    /**
     * Returns the output layer, the last layer of this network.
     *
     * @return the output layer, or {@code null} if none was added
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#output-layer">Glossary: output layer</a>
     */
    public OutputLayer getOutputLayer() {
        return outputLayer;
    }

    /**
     * Sets a label for each output, such as the class names.
     *
     * @param outputLabels the labels, in the order of the outputs
     */
    public void setOutputLabels(String... outputLabels) {
        this.outputLabels = outputLabels;
    }

    /**
     * Returns the labels of the outputs.
     *
     * @return the labels, or {@code null} if none were set
     */
    public String[] getOutputLabels() {
        return outputLabels;
    }

    /**
     * Returns the label of the given output.
     *
     * @param i the position of the output
     * @return the label
     * @throws NullPointerException if no labels were set
     */
    public String getOutputLabel(int i) {
        return outputLabels[i];
    }

    /**
     * Sets which layer is the input layer. Builders call this method.
     *
     * @param inputLayer the input layer
     */
    protected void setInputLayer(InputLayer inputLayer) {
        this.inputLayer = inputLayer;
    }

    /**
     * Sets which layer is the output layer. Builders call this method.
     *
     * @param outputLayer the output layer
     */
    protected void setOutputLayer(OutputLayer outputLayer) {
        this.outputLayer = outputLayer;
    }

    /**
     * Returns the loss function, which measures how wrong the predictions are
     * during training.
     *
     * @return the loss function, or {@code null} if none was set
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#loss-function">Glossary: loss function</a>
     */
    public LossFunction getLossFunction() {
        return lossFunction;
    }

    /**
     * Sets the loss function, and tells the output layer which kind of loss
     * it is.
     *
     * @param lossFunction the loss function
     * @throws NullPointerException if this network has no output layer
     */
    public void setLossFunction(LossFunction lossFunction) {
        this.lossFunction = lossFunction;
        if (lossFunction instanceof MeanSquaredErrorLoss) {
            outputLayer.setLossType(LossType.MEAN_SQUARED_ERROR);
        } else if ((lossFunction instanceof CrossEntropyLoss) || (lossFunction instanceof BinaryCrossEntropyLoss)) {
            outputLayer.setLossType(LossType.CROSS_ENTROPY);
        }
    }

    /**
     * Returns the name of this network.
     *
     * @return the name, or {@code null} if none was set
     */
    public String getLabel() {
        return label;
    }

    /**
     * Sets the name of this network.
     *
     * @param label the name
     */
    public void setLabel(String label) {
        this.label = label;
    }

    /**
     * Returns the sum of the squares of all weights, the quantity that L2
     * regularization keeps small. The trainer adds it to the reported loss.
     *
     * @implNote In a {@link ConvolutionalNetwork}, the flatten layer that the
     * builder adds shares the weights of the next layer, so those weights are
     * counted twice.
     *
     * @return the sum over all layers except the input layer
     */
    public float getL2RegSum() {
        regularizationSum = 0;
        for (int i = 1; i < layers.size(); i++) {   // starts from 1 to skip input layer which dont have any weights
            regularizationSum += layers.get(i).getL2WeightSum();
        }
        return regularizationSum;
    }

    /**
     * Returns the sum of the absolute values of all weights, the quantity
     * that L1 regularization keeps small. See also {@link #getL2RegSum()}.
     *
     * @return the sum over all layers except the input layer
     */
    public float getL1RegSum() {
        regularizationSum = 0;
        for (int i = 1; i < layers.size(); i++) {   // starts from 1 to skip input layer which dont have any weights
            regularizationSum += layers.get(i).getL1WeightSum();
        }
        return regularizationSum;
    }

    /**
     * Returns the trainer, where you set the training options before calling
     * {@link #train(DataSet)}.
     *
     * @return the trainer
     */
    @Override
    public T getTrainer() {
        return trainer;
    }

    /**
     * Sets the trainer.
     *
     * @param trainer the trainer
     */
    @Override
    public void setTrainer(T trainer) {
        this.trainer = trainer;
    }

    /**
     * Returns the scaler applied to each input.
     *
     * @return the scaler, or {@code null} if none was set
     */
    public AbstractScaler getNormalizer() {
        return normalizer;
    }

    /**
     * Sets a scaler that {@link #setInput(TensorBase)} and {@code predict}
     * apply to each input, so that a saved network scales new inputs the same
     * way as its training data. It is saved with the network.
     *
     * @apiNote Set it after training, on the scaler that you already applied
     * to the training data. If it is set during training, the training data
     * is scaled again every epoch; see {@link #setInput(TensorBase)}.
     *
     * @param normalizer the scaler, or {@code null} for none
     */
    public void setNormalizer(AbstractScaler normalizer) {
        this.normalizer = normalizer;
    }

    /**
     * Returns a description of every layer, one line per layer.
     *
     * @return the description
     */
    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        layers.stream().forEach(layer -> sb.append(layer.toString()).append(System.lineSeparator()));

        return sb.toString();
    }

    /**
     * Loads a saved network and creates the parts that are not saved: the
     * thread pool and each layer's working data. The number of threads is
     * chosen again, for the computer that loads the network.
     *
     * @param ois the stream to read from
     * @throws ClassNotFoundException if a saved class cannot be found
     * @throws IOException if reading fails
     */
    private void readObject(ObjectInputStream ois) throws ClassNotFoundException, IOException {
       // DeepNetts.checkLicense();
        ois.defaultReadObject();
        if (DeepNetts.getInstance().useCuda()) {            
          //  cudaHandles = new CudaHandles(arena);
            this.arena = Arena.ofConfined(); 
          //  cudaHandles = AcceleratorService.defaultProvider().createAcceleratorHandle(arena);
        }
        if (DeepNetts.getInstance().isMultithreaded()) {
            threadPool = new DeepNettsThreadPool();
        }

        layers.forEach((layer) -> {
            if (DeepNetts.getInstance().useCuda()) {
              //  layer.setCudaHandles(cudaHandles);
            }
            if (DeepNetts.getInstance().isMultithreaded()) {
                layer.setThreadPool(threadPool);
            }

            layer.initTransientFields(); // ovo sam radio zbog threadova,ali ne i smeo jer zeznamen deserijalizovane tezine. posebna metoda za runtime         
        });
        setThreadsBySize(true);
    }

    /**
     * Gives this network a thread pool if its largest layer is large enough,
     * and prepares the layers for it. Does nothing if the user has set the
     * number of threads. The builders call this method after they create the
     * layers, and loading calls it at the end.
     *
     * <p>The size of a layer is the number of multiplications it needs for one
     * sample: the number of weights in a fully connected layer, and the number
     * of weights times the width and height of the output in a convolutional
     * layer. Other layers, including the output layer, are not counted. For the
     * limit, see {@link DeepNetts#getThreadsFor(long)}.
     *
     * <p>{@link CBOWNetwork} and {@link SkipGramNetwork} get several threads
     * whatever their size.
     *
     * @param loaded whether this network was loaded from a file
     * @throws ClassCastException if this is a convolutional network in batch
     *         mode with a large layer, because batch mode needs 1 thread
     * @implNote Two other kinds of networks also get several threads whatever
     *           their size, because they can fail with 1: a network with only an input
     *           layer and a softmax output layer, and a loaded convolutional
     *           network that is not in batch mode. A small one therefore uses 1
     *           thread when it is built and several after it is loaded.
     */
    void setThreadsBySize(boolean loaded) {
        DeepNetts deepNetts = DeepNetts.getInstance();
        if (deepNetts.isMaxThreadsSet()) {
            return;
        }

        long largestLayer = 0;
        boolean convolutional = false;
        for (AbstractLayer layer : layers) {
            if (layer instanceof FullyConnectedLayer && !(layer instanceof DropoutLayer)) {
                largestLayer = Math.max(largestLayer, layer.getWeights().numElements());
            } else if (layer instanceof ConvolutionalLayer) {
                largestLayer = Math.max(largestLayer, (long) layer.getWeights().numElements() * layer.getWidth() * layer.getHeight());
                convolutional = !layer.isBatchMode(); // in batch mode it is built with 1 thread, and can be loaded only with 1
            }
        }

        // these two can fail with 1 thread, so they get several whatever their size: softmax right after
        // the input layer, and a convolutional network that was saved while it used several threads
        boolean onlySoftmax = layers.size() == 2 && outputLayer instanceof SoftmaxOutputLayer;
        boolean embeddings = this instanceof CBOWNetwork || this instanceof SkipGramNetwork; // always several, as before
        int threads = onlySoftmax || embeddings || (loaded && convolutional)
                ? DeepNettsThreadPool.getMaxThreadsNum()
                : deepNetts.getThreadsFor(largestLayer);
        if (threads == 1) {
            return;
        }

        threadPool = new DeepNettsThreadPool(threads);
        deepNetts.runWithMaxThreads(threads, () -> {
            for (AbstractLayer layer : layers) {
                layer.setThreadPool(threadPool);
                layer.initTransientFields();
            }
        });
    }

    /**
     * Returns the preprocessing applied to each input.
     *
     * @return the preprocessing, or {@code null} if none was set
     */
    public Preprocessing<Tensor> getPreprocessing() {
        return preprocessing;
    }

    /**
     * Sets preprocessing to apply to each input. Only
     * {@link ConvolutionalNetwork} uses it, in place, before the normalizer.
     * To save the network, it must also be {@code Serializable}.
     *
     * @param preprocessing the preprocessing, or {@code null} for none
     */
    public void setPreprocessing(Preprocessing<Tensor> preprocessing) {
        this.preprocessing = preprocessing;
    }

    /**
     * Saves this network to a file using Java serialization, with its
     * weights, trainer, loss function and normalizer.
     *
     * @param fileName the file to write
     * @throws IOException if writing fails
     */
    public void save(String fileName) throws IOException {
        FileIO.writeToFile(this, fileName);
    }

    /**
     * Loads a network saved with {@link #save(String)}.
     *
     * @apiNote Load only files you trust. Java deserialization can run code
     * from a crafted file.
     *
     * @param <T> the type of the network
     * @param fileName the file to read
     * @param clazz the class of the network, such as
     *        {@code FeedForwardNetwork.class}
     * @return the network
     * @throws ClassCastException if the file holds a different class
     * @throws ClassNotFoundException if a saved class cannot be found
     * @throws IOException if reading fails
     */
    public static <T> T load(String fileName, Class<T> clazz) throws IOException, ClassNotFoundException {
        T neuralNet;
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(fileName))) {
            neuralNet = clazz.cast(ois.readObject());
        }
        return neuralNet;
    }

    /**
     * Returns whether this network is training or making predictions.
     *
     * @return the mode
     */
    public Mode getMode() {
        return mode;
    }

    /**
     * Sets the mode of this network and of all its layers. The trainer calls
     * this method.
     *
     * @param mode the mode
     */
    public void setMode(Mode mode) {
        this.mode = mode;
        for (AbstractLayer layer : getLayers()) {
            layer.setMode(mode);
        }
    }

    /**
     * Returns the thread pool that the layers share.
     *
     * @return the thread pool, or {@code null} with one thread
     */
    public DeepNettsThreadPool getThreadPool() {
        return threadPool;
    }

    /**
     * Releases native memory used for GPU computation.
     *
     * @implNote Without GPU support, which this edition does not have, this
     * method throws {@code NullPointerException}. It does not shut down the
     * thread pool.
     *
     * @throws Exception if releasing fails
     */
    @Override
    public void close() throws Exception {
        arena.close(); // ovde bi zapravi trebao i da prodjes kroz graph svih cuda tenzora. da oslobodis gpu i native memoriju, treba mi graph za to, i da prodjem kroz sve nodes/tenzore i druge pomocne memorije koje se kreiraju u rADU
    }

}
