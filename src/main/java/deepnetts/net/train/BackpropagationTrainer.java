 package deepnetts.net.train;

import deepnetts.net.train.opt.OptimizerType;
import deepnetts.core.DeepNetts;
import deepnetts.data.ImageSet;
import deepnetts.net.NeuralNetwork;
import deepnetts.net.layers.AbstractLayer;

import javax.visrec.ml.eval.EvaluationMetrics;
import deepnetts.net.ConvolutionalNetwork;
import deepnetts.net.FeedForwardNetwork;
import deepnetts.net.layers.DropoutLayer;
import deepnetts.net.loss.BinaryCrossEntropyLoss;
import deepnetts.net.loss.CrossEntropyLoss;
import deepnetts.net.loss.LossFunction;
import deepnetts.util.FileIO;
import java.io.IOException;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Properties;
import javax.visrec.ml.data.DataSet;
import java.io.ObjectInputStream;
import java.util.LinkedList;
import deepnetts.data.MLDataItem;
import deepnetts.eval.ClassificationMetrics;
import deepnetts.net.Mode;
import deepnetts.net.layers.FlattenLayer;
import deepnetts.net.layers.MaxPoolingLayer;
import deepnetts.net.train.opt.AdaDeltaOptimizer;
import deepnetts.net.train.opt.AdamOptimizer;
import deepnetts.net.train.opt.LearningRateDecay;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.TensorBase;
import deepnetts.util.Debugger;
import deepnetts.util.ImagePreprocessing;
import java.sql.BatchUpdateException;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Trains a network with <a href="https://www.deepnetts.com/cookbook/glossary/#backpropagation">backpropagation</a>
 * and an optimizer. Every network creates one; get it with
 * {@code net.getTrainer()}, set the options and call
 * {@code net.train(trainingSet)}.
 *
 * <p>For each epoch the trainer goes through the training set. For each
 * sample (or batch) it sets the input, which runs the forward pass, gets
 * the output errors from the loss function, runs the backward pass and
 * applies the weight changes. After each epoch it computes the training
 * loss and accuracy (and, with a validation set, the validation loss and
 * accuracy), logs them, sends {@code EPOCH_FINISHED} to the listeners and
 * checks the stop conditions: see the package description.
 *
 * <table class="striped">
 *   <caption>Main settings and their defaults</caption>
 *   <thead>
 *     <tr><th scope="col">Setter</th><th scope="col">Default</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row">{@link #setStopEpochs(long)}</th>
 *         <td>100,000</td></tr>
 *     <tr><th scope="row">{@link #setStopError(float)}</th><td>0.01</td></tr>
 *     <tr><th scope="row">{@link #setStopAccuracy(float)}</th><td>1.0</td></tr>
 *     <tr><th scope="row">{@link #setLearningRate(float)}</th>
 *         <td>0.01</td></tr>
 *     <tr><th scope="row">{@link #setOptimizer(OptimizerType)}</th>
 *         <td>{@code SGD}</td></tr>
 *     <tr><th scope="row">{@link #setMomentum(float)}</th><td>0.5</td></tr>
 *     <tr><th scope="row">{@link #setShuffle(boolean)}</th>
 *         <td>{@code false}</td></tr>
 *     <tr><th scope="row">{@link #setEarlyStopping(boolean)}</th>
 *         <td>{@code false}</td></tr>
 *     <tr><th scope="row">{@link #setClassWeights(ClassWeights)}</th>
 *         <td>on only for imbalanced classes</td></tr>
 *   </tbody>
 * </table>
 *
 * @apiNote "Accuracy" is the {@code ACCURACY} value of
 * {@link deepnetts.eval.ClassifierEvaluator} for a classifier (with more
 * than two classes this is not the share of correct predictions; see that
 * class) and the
 * <a href="https://www.deepnetts.com/cookbook/glossary/#r-squared-r2">coefficient of determination (R squared)</a>
 * for regression. Computing it
 * runs the network over the whole training set once more after every
 * epoch.
 *
 * @see deepnetts.net.train.opt
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#training">Glossary: training</a>
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#epoch">Glossary: epoch</a>
 * @since 4.0.0
 */
public class BackpropagationTrainer implements Trainer, Serializable {

    private static final long serialVersionUID = -1958466558128441351L;

    /**
     * The most epochs to train; see {@link #setStopEpochs(long)}.
     *
     * @serial
     */
    private long maxEpochs = 100000L;

    /**
     * The loss at which training stops; see {@link #setStopError(float)}.
     *
     * @serial
     */
    private float stopError = 0.01f;

    /**
     * The learning rate given to every layer when training starts.
     *
     * @serial
     */
    private float learningRate = 0.01f;
    
    private static final float NOT_SET = -1;

    /**
     * The dropout rate, 0 for none, or {@link #NOT_SET} to leave the dropout
     * layers of the network as they are.
     *
     * @serial
     */
    private float dropout = NOT_SET;

    /**
     * The optimizer that every layer uses.
     *
     * @serial
     */
    private OptimizerType optType = OptimizerType.SGD;

    /**
     * The momentum given to every layer; used by the momentum optimizer.
     *
     * @serial
     */
    private float momentum = 0.5f;

    /**
     * Whether the last training used batches; set from the data.
     *
     * @serial
     */
    private boolean batchMode = false;

    /**
     * The batch size of the last training; set from the data.
     *
     * @serial
     */
    private int batchSize;

    /**
     * Whether training should stop after the current sample or epoch.
     *
     * @serial
     */
    private boolean stopTraining = false;

    /**
     * The current epoch, counted from 1.
     *
     * @serial
     */
    private int epoch;

    /**
     * The validation loss of the last epoch.
     *
     * @serial
     */
    private float valLoss=0;

    /**
     * The training and validation accuracy of the last epoch.
     *
     * @serial
     */
    private float trainAccuracy=0, valAccuracy=0;
    /**
     * The training accuracy at which training stops.
     *
     * @serial
     */
    private float stopAccuracy = 1;

    /**
     * The training loss of the last epoch.
     *
     * @serial
     */
    private float totalTrainingLoss;

    /**
     * Whether to shuffle the training set before each epoch.
     *
     * @serial
     */
    private boolean shuffle = false;

    /**
     * The class weights that the user chose, or {@code null} to let the
     * trainer decide; see {@link #setClassWeights(ClassWeights)}.
     *
     * @serial
     */
    private ClassWeights classWeights;

    /**
     * The weight of each class in the current training, or {@code null} for
     * none. Computed when training starts.
     */
    private transient float[] classWeightValues;
    
    /**
     * The network this trainer trains.
     *
     * @serial
     */
    private NeuralNetwork<?> neuralNet;

    /**
     * The training set of the current training.
     */
    private transient DataSet<? extends MLDataItem> trainingSet;

    /**
     * The validation set, or {@code null}. It is kept between trainings.
     */
    private transient DataSet<? extends MLDataItem> validationSet;

    /**
     * The network's loss function, read when training starts.
     *
     * @serial
     */
    private LossFunction lossFunction;

    /**
     * Whether to save the network every {@link #snapshotEpochs} epochs.
     *
     * @serial
     */
    private boolean trainingSnapshots = false;
    /**
     * How often, in epochs, to save a snapshot.
     *
     * @serial
     */
    private int snapshotEpochs = 5;    
    /**
     * The start of the snapshot file names.
     *
     * @serial
     */
    private String snapshotPath = ""; // snapshot path    
      
    /**
     * Whether early stopping is on.
     *
     * @serial
     */
    private boolean earlyStopping = false;

    /**
     * How often, in epochs, early stopping checks the loss.
     *
     * @serial
     */
    private int checkpointEpochs=1;

    /**
     * The smallest loss decrease that early stopping counts as progress.
     *
     * @serial
     */
    private float earlyStoppingMinLossChange=0.0001f;

    /**
     * How many checks without progress stop the training.
     *
     * @serial
     */
    private int earlyStoppingPatience = 3;
    /**
     * Checks without progress so far. It is not reset between trainings.
     *
     * @serial
     */
    private int earlyStoppingCheckpointCount = 0; // checkpoint counter during training

    /**
     * The loss at the previous early stopping check.
     *
     * @serial
     */
    private float prevCheckpointLoss=0;


    //private transient Evaluator<NeuralNetwork, DataSet<? extends MLDataItem>> eval = new ClassifierEvaluator();

    //regularization l1 or l2 add to loss
    /**
     * The L2 and L1 regularization factors given to every layer.
     *
     * @serial
     */
    private float regL2=0, regL1=0;
    
    /**
     * The training loss of the last 10 epochs.
     *
     * @serial
     */
    private LinkedList<Float> lossHistory = new LinkedList<>(); // mozda linked queue duzine zadate
    
    /**
     * How fast the loss fell over the last 3, 5 and 10 epochs, for logging.
     *
     * @serial
     */
    private float[] avgConvergenceSpeeed = new float[3];


    /**
     * The listeners. They are not saved with the network.
     */
    private transient List<TrainingListener> listeners = new ArrayList<>(); // TODO: add WeakReference for all listeners

    /**
     * Whether to log the convergence speed each epoch.
     *
     * @serial
     */
    private boolean extendedLogging = false;
    
    private static final Logger LOGGER = Logger.getLogger(DeepNetts.class.getName());


    /**
     * Creates a trainer for the given network. Networks create their own
     * trainer; you don't need this constructor.
     *
     * @param neuralNet the network to train
     */
    public BackpropagationTrainer(NeuralNetwork neuralNet) {
        this.neuralNet = neuralNet;
    }

    /**
     * Creates a trainer from settings, without a network.
     *
     * @apiNote A trainer created this way has no network, so {@code train}
     * throws {@code NullPointerException}. It is only useful as a holder of
     * settings.
     *
     * @param prop the settings; see {@link #setProperties(Properties)}
     */
    public BackpropagationTrainer(Properties prop) {
        setProperties(prop); // all this should be done in setProperties
        // a kako ovaj setuje neuronsku mrezu sa setN
//        this.maxError = Float.parseFloat(prop.getProperty(PROP_MAX_ERROR));
//        this.maxEpochs = Integer.parseInt(prop.getProperty(PROP_MAX_EPOCHS));
//        this.learningRate = Float.parseFloat(prop.getProperty(PROP_LEARNING_RATE));
//        this.momentum = Float.parseFloat(prop.getProperty(PROP_MOMENTUM));
//        this.batchMode = Boolean.parseBoolean(prop.getProperty(PROP_BATCH_MODE));
//        this.batchSize = Integer.parseInt(prop.getProperty(PROP_BATCH_SIZE));
    }
    
    /**
     * Trains the network and, after each epoch, measures the loss and
     * accuracy on the validation set too. Early stopping then uses the
     * validation loss.
     *
     * @implNote The validation set is kept: later calls to
     * {@link #train(DataSet)} still use it.
     *
     * @param trainingSet the examples to learn from
     * @param validationSet examples not used for learning, to measure how
     *        well the network does on new data
     * @throws IllegalArgumentException if the training set is {@code null}
     *         or empty
     */
    public void train(DataSet<MLDataItem> trainingSet, DataSet<MLDataItem> validationSet) {
        this.validationSet = validationSet;
        train(trainingSet);
    }
    
    /**
     * Splits the given data into a training set and a validation set, then
     * trains as {@link #train(DataSet, DataSet)} does.
     *
     * @implNote Splitting shuffles the given data set in place. Part sizes
     * are rounded down, so an item may be left out of both parts.
     *
     * @param trainingSet the data to split
     * @param valSplit the share of the data to use for validation, such as
     *        0.2 for 20%
     * @throws IllegalArgumentException if {@code valSplit} is not between 0
     *         and 1
     */
    public void train(DataSet<?> trainingSet, double valSplit) {
        DataSet[] trainValSets = (DataSet[]) trainingSet.split(1-valSplit, valSplit);
        this.validationSet = trainValSets[1];
        train(trainValSets[0]);
    }    

    /**
     * Trains the network on the given examples until a stop condition is
     * met. Calling it again continues from the current weights.
     *
     * <p>When training starts, the trainer gives every layer the learning
     * rate, momentum, optimizer, regularization and dropout set here. It
     * chooses batch mode if the targets are {@code Tensor2D}. When it ends,
     * the network is in inference mode, and for an {@code ImageSet} the
     * network gets the image preprocessing of the data set.
     *
     * <p>For classification, it also counts the samples of each class and
     * computes the class weights; see {@link #setClassWeights(ClassWeights)}.
     *
     * @implNote If the loss becomes {@code NaN}, training stops; the weights
     * stay {@code NaN} and {@link #getTrainingLoss()} returns the previous
     * loss. The trainer also stores each sample's loss in the data set, with
     * {@code setError} on each item.
     *
     * @param trainingSet the examples; their inputs and targets must match
     *        the network's input and output layers
     * @throws ArrayIndexOutOfBoundsException if the network has one output
     *         and a cross-entropy loss, and a target does not round to 0 or 1
     * @throws IllegalArgumentException if the training set is {@code null}
     *         or empty, or if the number of weights given to
     *         {@link ClassWeights#of(float...)} is not the number of classes
     */
    @Override
    public void train(DataSet<? extends MLDataItem> trainingSet) {

        if (trainingSet == null) {
            throw new IllegalArgumentException("Argument trainingSet cannot be null!");
        }
        if (trainingSet.size() == 0) {
            throw new IllegalArgumentException("Training set cannot be empty!");
        }

        this.trainingSet = trainingSet;
        neuralNet.setOutputLabels(trainingSet.getTargetColumnsNames());

        int trainingSamplesCount = trainingSet.size();
        stopTraining = false;

//        if (batchMode && (batchSize == 0)) {
//            batchSize = trainingSamplesCount;
//        }
        // get batch mode and batch siz efrom the network
        if (trainingSet.get(0).getTargetOutput() instanceof Tensor2D target) {
            // neuralNet.get
            batchMode = true;
            batchSize = target.cols();
            // ali ako je izlaz isto slika 2d tensor ovo nece raditi - redefinisi nekako
        } else {
            batchMode = false;
        }
        

        if (dropout != NOT_SET) {
            neuralNet.setDropout(dropout);
        }
        neuralNet.setMode(Mode.TRAIN);
        // set properties to all layers
        for(int i=1; i<neuralNet.getLayers().size(); i++) {
            AbstractLayer layer = neuralNet.getLayers().get(i);

            if (layer instanceof MaxPoolingLayer) continue; // this type layer dont have optimizer, learning rate, etc
            
            layer.setLearningRate(learningRate);
            layer.setMomentum(momentum);
            if (regL2 != 0) layer.setL2Regularization(regL2);
            if (regL1 != 0) layer.setL1Regularization(regL1);                        
            layer.setBatchMode(batchMode);
            layer.setBatchSize(batchSize);
            layer.setOptimizerType(optType);
            if (!(layer instanceof FlattenLayer || layer instanceof DropoutLayer)) {
                if (optType == OptimizerType.ADADELTA )  addListener((AdaDeltaOptimizer)layer.getOptimizer());
                if (optType == OptimizerType.ADAM )  addListener((AdamOptimizer)layer.getOptimizer());
            }
                
        }
        
       
        lossFunction = neuralNet.getLossFunction();

        //float[] outputError;
        TensorBase outputError;
        epoch = 0;
        totalTrainingLoss = 0;
        float prevTotalLoss = 0, totalLossChange;
        long startTraining, endTraining, trainingTime, startEpoch, endEpoch, epochTime;

        LOGGER.info("------------------------------------------------------------------------");
        LOGGER.info("TRAINING NEURAL NETWORK");
        LOGGER.info("------------------------------------------------------------------------");

        classWeightValues = prepareClassWeights();

        fireTrainingEvent(TrainingEvent.STARTED);
        startTraining = System.currentTimeMillis();
        
        // calculate initial loss before first iteration
        prevTotalLoss = lossFunction.valueFor(neuralNet, trainingSet);        
        LOGGER.log(Level.INFO, "Initial Train Error:"+ prevTotalLoss);
        
        do {
            epoch++;
            lossFunction.reset();
            valLoss=0;
            trainAccuracy=0;
            valAccuracy=0;

            if (shuffle) {  // maybe remove this from here, dont autoshuffle, for time series not needed - settings for Trainer
                trainingSet.shuffle(); // dataset should be shuffled before each epoch http://ruder.io/optimizing-gradient-descent/index.html#adadelta
            }
            int sampleCounter = 0;

            fireTrainingEvent(TrainingEvent.EPOCH_STARTED);
            startEpoch = System.currentTimeMillis();            

            for (MLDataItem tsItem : trainingSet) { // for all items in trainng set
                sampleCounter++;
                neuralNet.setInput(tsItem.getInput());   // set network input and automaticaly trigger  forward pass
                outputError = lossFunction.addPatternError(neuralNet.getOutputAsTensor(), tsItem.getTargetOutput()); // error for batch
                if (classWeightValues != null) applyClassWeights(outputError, tsItem.getTargetOutput());
                tsItem.setError(lossFunction.getPatternLoss()); // kako ovde dobiti i setovat error sa losom za tekuci item?
                neuralNet.setOutputError(outputError);
                neuralNet.backward(); // do the backward propagation using current outputError - should I use outputError as a param here?

                neuralNet.applyWeightChanges();  

                fireTrainingEvent(TrainingEvent.Type.ITERATION_FINISHED); // BATCH_FINISHED?

                if (stopTraining) break; // if training was stoped externaly by calling stop() method
            }

           if (regL2!=0) lossFunction.addRegularizationSum(regL2 * neuralNet.getL2RegSum()); // 0.00001f
                else if (regL1!=0) lossFunction.addRegularizationSum(regL1 * neuralNet.getL1RegSum());
         
            //   batch weight update after entire data set - ako vrlicina dataseta nije deljiva sa batchSize - ostatak
            if (isBatchMode() && (trainingSamplesCount % batchSize != 0)) { // full batch. zarga ovaj gore ne pokriva? @CHECK: da li je ovo dobar uslov
                neuralNet.applyWeightChanges();
            }

            endEpoch = System.currentTimeMillis();
                     
            totalTrainingLoss = lossFunction.getTotal(); // - da li total error za ceo data set ili samo za mini  batch? lossFunction.getTotalError()
            totalLossChange = totalTrainingLoss - prevTotalLoss; // todo: pamti istoriju ovoga i crtaj funkciju, to je brzina konvergencije na 10, 100, 1000 iteracija paterna - ovo treba meriti. Ovo moze i u loss funkciji
                                  
            neuralNet.setMode(Mode.INFERENCE); // evaluate without dropout
            // calculateEvaluationMetrics - mora da se napravi za batch
            trainAccuracy = calculateEvaluationMetric(this.trainingSet);  // ovo zameniti sa RMSE za regresiju i gore iznad // ako nije zadat valdiation set nemoj ni da pises?            

            if (validationSet != null) {    // kako da znam da li je klasifikacija ili regresija? mozda da imam neki setting, flag?
                valLoss = lossFunction.valueFor(neuralNet, validationSet);// lossFor(validationSet);   // pre je i test loss
                valAccuracy = calculateEvaluationMetric(validationSet);// da li ovo da radim ovde ili na event. bolje ovde zbog sinhronizacije
            }

            neuralNet.setMode(Mode.TRAIN);

            epochTime = endEpoch - startEpoch;
            // todo: validation error change!!! or validation  stall - decrease learning rate - create a bunch of listeners/rules that can influence training

            if (Float.isNaN(totalTrainingLoss)) {
                // TODO: revert network to previous epoch - last known working state and stop the training (opcija za snimanje mreze na svakom checkpointu )
                stopTraining = true;
                totalTrainingLoss = prevTotalLoss; // save prev loss (if NaN occured) sve somewehere this info NaN during training
                LOGGER.info("The training was interrupted due to NaN value before completing all Epochs. Epochs completed: " + epoch + "/" + maxEpochs);                
            } else {
                prevTotalLoss = totalTrainingLoss; // if it is not null set as prev loss
            }

            fireTrainingEvent(TrainingEvent.EPOCH_FINISHED);

            // EARLY STOPPING - DEBUG
            // prevCheckpointTestLoss == 0 , kolikoj evalLoss ak onema valdatio seta?
            // check for early stopping condition in each checkpointEpochs
            if (earlyStopping && (epoch > 0 && epoch % checkpointEpochs == 0)) {
                if (prevCheckpointLoss == 0) {
                    if (validationSet != null) {
                        prevCheckpointLoss = valLoss;
                    } else {
                        prevCheckpointLoss = totalTrainingLoss;
                    }
                } else {
                    // kako inicijalizovati i dodeljivati prevCheckpointLoss, ne sme biti nula jer ceodmah poceti da broji, gde i kadadodeliti pocetnu vrednost?
                    float lossChange = 0;
                    if (validationSet != null) {
                        lossChange = prevCheckpointLoss - valLoss;
                    } else {
                        lossChange = prevCheckpointLoss - totalTrainingLoss;
                    }

                    // ako je zadat validation set racunati promenu greske za validation set
                    // ako nije racunati promenu vrednosti loss-a za trening set                
                    // ne treba prevCheckpointTestLoss da bud 100 n apocetku
                    // ako je promena greske izmedju dva checkpointa previse mala ili negativna (loss raste)
                    if (lossChange < earlyStoppingMinLossChange) {
                        earlyStoppingCheckpointCount++;

                        if (earlyStoppingCheckpointCount == earlyStoppingPatience) { // ako se to desilonekoliko puta
                            stop(); // stop if test change between two checkpoints is smaller than minDeltaLoss, (that is test loss is growing, stagnating or lowering too slow)
                        }

                    } else {
                        earlyStoppingCheckpointCount = 0;  // reset counter for loss growth or stagnation
                    }

                    // save network at this checkpoint since loss if going down
                    if (validationSet != null) {
                        prevCheckpointLoss = valLoss;
                    } else {
                        prevCheckpointLoss = totalTrainingLoss;
                    }                 
                }
            }

            // make training snapshots every snapshotEpochs
            if (trainingSnapshots && (epoch > 0 && epoch % snapshotEpochs == 0)) {
                try { // save to some tmp file only if test loss was smaller
                    FileIO.writeToFile(neuralNet, snapshotPath + "_epoch_" + epoch + ".dnet"); // TODO: use constant for extension
                } catch (IOException ex) { // Catching
                    LOGGER.info(ex.getMessage());
                }                
            }
            
            lossHistory.add(totalTrainingLoss);
            if (lossHistory.size() > 10) lossHistory.removeFirst(); // loss history buffer
            
            // avg convergence speed for: 3, 5, 10 epochs           
           calculateAvgConvergenceSpeed();    
           
            if (validationSet != null)
                LOGGER.log(Level.INFO, "Epoch:"+epoch+", Time:"+epochTime+"ms, TrainError:"+totalTrainingLoss+", TrainErrorChange:"+totalLossChange+", TrainAccuracy:"+trainAccuracy+", ValError:"+valLoss+", ValAccuracy:"+valAccuracy); // dodaj train i val accuracy
           //     LOGGER.log(Level.INFO, "Epoch:{0}, Time:{1}ms, TrainError:{2}, TrainErrorChange:{3}, TrainAccuracy: {4}, ValError:{5}, ValAccuracy: {6}", new Object[]{epoch, epochTime, totalTrainingLoss, totalLossChange, trainAccuracy, valLoss, valAccuracy});// dodaj train i val accuracy
            else {
                if (extendedLogging) {
                    LOGGER.info( "Epoch:" + epoch + ", Time:" + epochTime + "ms, TrainError:" + totalTrainingLoss + ", TrainErrorChange:" + totalLossChange +
                                    ", AvgConvSpeed3: "+avgConvergenceSpeeed[0] +
                                    ", AvgConvSpeed5: "+avgConvergenceSpeeed[1] + 
                                    ", AvgConvSpeed10: "+avgConvergenceSpeeed[2] +
                                    ", TrainAccuracy: "+trainAccuracy);           
                } else {
                    LOGGER.log(Level.INFO, "Epoch:"+epoch+", Time:"+epochTime+"ms, TrainError:"+totalTrainingLoss+", TrainErrorChange:"+totalLossChange+", TrainAccuracy:"+trainAccuracy);
                    //CudaHelper.cudaGetMemInfo();
                }
            }
                
            stopTraining = stopTraining || ((epoch == maxEpochs) || (totalTrainingLoss <= stopError));    
            stopTraining =  stopTraining || (trainAccuracy >= stopAccuracy); // stop if accuracy reach 1 , more training would be overfitiing. This ,akes sense only for classification, but dont have any impact for regression
            
            //  store average convergence speed 3 5 10 epochs treba mi da poslednjih vrednosti za loss za training i validation
        } while (!stopTraining); // main training loop

        endTraining = System.currentTimeMillis();
        trainingTime = endTraining - startTraining;

        LOGGER.info(System.lineSeparator() + "TRAINING COMPLETED"); // or training interupted
        LOGGER.info("Total Training Time: " + trainingTime + "ms");
        LOGGER.info("------------------------------------------------------------------------");

        fireTrainingEvent(TrainingEvent.Type.STOPPED);
        //neuralNet.getThreadPool().shutdown(); // only for mutlithreaded ?? zasto ovo  ne bi trebalo...
        
        neuralNet.setMode(Mode.INFERENCE);
        
        // set preprocessing for network that should be used for inference
        if (trainingSet instanceof ImageSet) {
            ImagePreprocessing imgPreprocess = new ImagePreprocessing();
            ImageSet imageSet = (ImageSet)trainingSet;
            imgPreprocess.setInvertPixels(imageSet.getInvertImages());
            // imgPreprocess.setEnabled(true); ne zbog testseta
            if (imageSet.getZeroMeanPixels()) {
                imgPreprocess.setSubMean(true);
                imgPreprocess.setMean(imageSet.getMean());
            } else{
                imgPreprocess.setSubMean(false);
            }
            
            neuralNet.setPreprocessing(imgPreprocess);
        }
/*        
        if (neuralNet.getPreprocessing() != null) {
            // zasto image???
            ((ImagePreprocessing)neuralNet.getPreprocessing()).setEnabled(true);
        }        
*/        
    }

    /**
     * Returns the most epochs that training runs.
     *
     * @return the number of epochs
     */
    public long getMaxEpochs() {
        return maxEpochs;
    }
    
    /**
     * Sets the most epochs that training runs.
     *
     * @param maxEpochs the number of epochs
     * @return this trainer
     * @throws IllegalArgumentException if {@code maxEpochs} is not positive
     * @deprecated Use {@link #setStopEpochs(long)}, which does the same.
     */
    @Deprecated
    public BackpropagationTrainer setMaxEpochs(long maxEpochs) {
        if (maxEpochs <= 0) {
            throw new IllegalArgumentException("Max epochs should be greater then zero : " + maxEpochs);
        }
        this.maxEpochs = maxEpochs;
        return this;
    }
    /**
     * Sets the most epochs that training runs. The default is 100,000.
     *
     * @param stopEpochs the number of epochs
     * @return this trainer
     * @throws IllegalArgumentException if {@code stopEpochs} is not positive
     */
    public BackpropagationTrainer setStopEpochs(long stopEpochs) {
        return setMaxEpochs(stopEpochs);
    }
    
    /**
     * Returns the stop error, the same as {@link #getStopError()}.
     *
     * @return the stop error
     */
    public float getMaxError() {
        return stopError;
    }
    
    /**
     * Returns the loss at or below which training stops.
     *
     * @return the stop error
     */
    public float getStopError() {
        return stopError;
    }

    /**
     * Sets the loss at or below which training stops.
     *
     * @param maxError the stop error
     * @return this trainer
     * @throws IllegalArgumentException if {@code maxError} is negative
     * @deprecated Use {@link #setStopError(float)}, which does the same.
     */
    @Deprecated
    public BackpropagationTrainer setMaxError(float maxError) {
        setStopError(maxError);
        return this;
    }
    
    
    /**
     * Sets the loss at or below which training stops. The default is 0.01.
     *
     * @apiNote The right value depends on the loss and on the scale of the
     * targets. With the mean squared error and targets between 0 and 1, the
     * default is often reached in the first epochs, long before the network
     * is good. Use 0 to stop only by epochs, accuracy or early stopping.
     *
     * @param stopError the stop error
     * @return this trainer
     * @throws IllegalArgumentException if {@code stopError} is negative
     */
    public BackpropagationTrainer setStopError(float stopError) {
        if (stopError < 0) {
            throw new IllegalArgumentException("Stop error cannot be negative: " + stopError);
        }

        this.stopError = stopError;
        return this;
    }    

    /**
     * Returns the training accuracy at or above which training stops.
     *
     * @return the stop accuracy
     */
    public float getStopAccuracy() {
        return stopAccuracy;
    }

    /**
     * Sets the training accuracy at or above which training stops. The
     * default, 1.0, stops a classifier as soon as it gets every training
     * sample right. For regression this is compared with R squared.
     *
     * @param stopAccuracy the stop accuracy; a value above 1 turns this
     *        condition off
     * @return this trainer
     */
    public BackpropagationTrainer setStopAccuracy(float stopAccuracy) {
        this.stopAccuracy = stopAccuracy;
        return this;
    }
    
    

    /**
     * Sets the learning rate, how big the weight changes are. The default is
     * 0.01. The right value depends on the optimizer; see
     * {@link deepnetts.net.train.opt}.
     *
     * @param learningRate the learning rate
     * @return this trainer
     * @throws IllegalArgumentException if {@code learningRate} is not greater
     *         than 0, or is greater than 1
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#learning-rate">Glossary: learning rate</a>
     */
    public BackpropagationTrainer setLearningRate(float learningRate) {
        if (learningRate <= 0) {
            throw new IllegalArgumentException("Learning rate cannot be negative or zero : " + learningRate);
        }
        if (learningRate > 1) {
            throw new IllegalArgumentException("Learning rate cannot be greater then 1 : " + learningRate);
        }

        this.learningRate = learningRate;
       
        return this;
    }

    /**
     * Returns the learning rate. With learning rate decay, this is the
     * current, decayed value.
     *
     * @return the learning rate
     */
    public float getLearningRate() {
        return learningRate;
    }    

    /**
     * Returns the network this trainer trains.
     *
     * @return the network
     */
    public NeuralNetwork<?> getNeuralNetwork() {
        return neuralNet;
    }
    
    /**
     * Changes the learning rate during training, in this trainer, every layer
     * and every optimizer. {@link deepnetts.net.train.opt.LearningRateDecay}
     * calls this method after each epoch.
     *
     * @implNote In a {@link deepnetts.net.ConvolutionalNetwork} this method
     * throws {@code NullPointerException}, because the flatten layer has no
     * optimizer. So learning rate decay can't be used with a convolutional
     * network.
     *
     * @param learningRate the new learning rate
     */
    public void updateLearningRate(float learningRate) {
        this.learningRate = learningRate;
        for(int i=1; i<neuralNet.getLayers().size(); i++) { // ovo treba da radi i na pocetku treninga i tokom treninga kad ga lr decay menja
            AbstractLayer layer = neuralNet.getLayers().get(i);            
            if (layer instanceof MaxPoolingLayer) continue; // this type layer dont have optimizer, learning rate, etc            
            layer.setLearningRate(learningRate);
            layer.getOptimizer().setLearningRate(learningRate);
        }
    }
    
    /**
     * Lowers the learning rate after every epoch, to
     * {@code learningRate / (1 + decayRate * epoch)}.
     *
     * @apiNote Call {@link #setLearningRate(float)} first. The decay starts
     * from the learning rate set when this method is called; a learning rate
     * set afterward is replaced by the decayed one after the first epoch.
     * Calling this method twice adds a second decay.
     *
     * @param decayRate how fast the learning rate falls; 0.5 halves it by
     *        epoch 2
     * @return this trainer
     * @see deepnetts.net.train.opt.LearningRateDecay
     */
    public BackpropagationTrainer setLearningRateDecay(float decayRate) {
        LearningRateDecay lrd = new LearningRateDecay(learningRate, decayRate);
        this.addListener(lrd);

        return this;
    }    

    /**
     * Sets the L2 regularization factor for every layer: training then also
     * pulls the weights toward 0, which reduces
     * <a href="https://www.deepnetts.com/cookbook/glossary/#overfitting">overfitting</a>. A typical value is between
     * 0.0001 and 0.01. The default, 0, turns it off.
     *
     * @implNote When training starts, a value of 0 is not passed to the
     * layers, so after training with L2 regularization, setting 0 does not
     * turn it off.
     *
     * @param regL2 the factor
     * @return this trainer
     */
    public BackpropagationTrainer setL2Regularization(float regL2) {
        this.regL2 = regL2;
        return this;
    }

    /**
     * Sets the L1 regularization factor for every layer, which pulls weights
     * toward exactly 0. If L2 is also set, only L2 is added to the reported
     * loss. The same note as for {@link #setL2Regularization(float)} applies.
     *
     * @param regL1 the factor
     * @return this trainer
     */
    public BackpropagationTrainer setL1Regularization(float regL1) {
        this.regL1 = regL1;
        return this;
    }

    
    /**
     * Returns whether the training set is shuffled before each epoch.
     *
     * @return whether to shuffle
     */
    public boolean getShuffle() {
        return shuffle;
    }

    /**
     * Sets whether to shuffle the training set before each epoch, which
     * usually helps training. The default is {@code false}. It shuffles the
     * data set itself, in place.
     *
     * @param shuffle whether to shuffle
     * @return this trainer
     */
    public BackpropagationTrainer setShuffle(boolean shuffle) {
        this.shuffle = shuffle;
        return this;
    }

    /**
     * Returns the class weights set with
     * {@link #setClassWeights(ClassWeights)}.
     *
     * @return the class weights, or {@code null} if none were set, even if
     *         the trainer turned them on by itself
     */
    public ClassWeights getClassWeights() {
        return classWeights;
    }

    /**
     * Sets how much the samples of each class count in training. Use it when
     * some classes have far fewer samples than others.
     *
     * <p>If you never call this method, the trainer decides when training
     * starts: if the largest class has at least 5 times as many samples as the
     * smallest, it uses {@link ClassWeights#sqrtBalanced()} and logs that it
     * did; otherwise it uses no weights. To train without weights in every
     * case, set {@link ClassWeights#none()}.
     *
     * <pre>{@code
     * net.getTrainer().setClassWeights(ClassWeights.of(1f, 5f));
     * }</pre>
     *
     * <p>Class weights work with the cross-entropy loss. With any other loss,
     * such as the mean squared error for regression, they are not used, and
     * the trainer logs that.
     *
     * @apiNote The weights change only what the network learns. The loss and
     * accuracy that the trainer reports, and that the stop conditions use, are
     * computed without them. To see how well small classes are recognized,
     * look at the recall of each class; see
     * {@link deepnetts.eval.ClassifierEvaluator}.
     *
     * @implNote Each sample is taken to belong to one class: the output with
     * the largest target, or, with one output, the target rounded to 0 or 1.
     * If one sample can have several labels, only the first of them decides
     * its weight, so use {@link ClassWeights#none()}. The rows of zeros that
     * {@link deepnetts.data.DataSets#createBatchedDataset} adds to fill the
     * last batch are counted as samples of class 0.
     *
     * @param classWeights the class weights
     * @return this trainer
     * @throws IllegalArgumentException if {@code classWeights} is
     *         {@code null}
     */
    public BackpropagationTrainer setClassWeights(ClassWeights classWeights) {
        if (classWeights == null) {
            throw new IllegalArgumentException("Class weights cannot be null, use ClassWeights.none() to turn them off!");
        }
        this.classWeights = classWeights;
        return this;
    }

    /**
     * Computes the class weights for the current training set, and logs them.
     *
     * @return the weight of each class, or {@code null} if training uses no
     *         weights
     * @throws IllegalArgumentException if the number of weights that the user
     *         gave is not the number of classes
     */
    private float[] prepareClassWeights() {
        boolean classification = lossFunction instanceof CrossEntropyLoss || lossFunction instanceof BinaryCrossEntropyLoss;
        if (!classification) {
            if (classWeights != null) {
                LOGGER.info("Class weights are only for classification, so they are not used here. You can remove setClassWeights.");
            }
            return null;
        }
        int[] samplesPerClass = countSamplesPerClass();
        ClassWeights chosen = chooseClassWeights(samplesPerClass);
        float[] weights = (chosen == null) ? null : chosen.compute(samplesPerClass);
        if (weights != null) {
            logClassWeights(weights, samplesPerClass);
        }
        return weights;
    }

    /**
     * Returns the class weights that the user set or, if there are none and
     * the classes are imbalanced, {@link ClassWeights#sqrtBalanced()}.
     *
     * @param samplesPerClass the number of samples of each class
     * @return the class weights, or {@code null} if none are needed
     */
    private ClassWeights chooseClassWeights(int[] samplesPerClass) {
        if (classWeights != null) {
            return classWeights;
        }
        if (!ClassWeights.isImbalanced(samplesPerClass)) {
            return null;
        }
        LOGGER.info("Classes are imbalanced, so class weights are turned on. To turn them off, use setClassWeights(ClassWeights.none()).");
        return ClassWeights.sqrtBalanced();
    }

    /**
     * Counts the samples of each class in the training set. In batch mode,
     * each column of a target is one sample.
     *
     * @return the number of samples of each class: two classes for a network
     *         with one output, otherwise one class per output
     */
    private int[] countSamplesPerClass() {
        int classCount = (lossFunction instanceof BinaryCrossEntropyLoss) ? 2 : neuralNet.getOutputLayer().getWidth();
        int[] counts = new int[classCount];
        for (MLDataItem item : trainingSet) {
            if (item.getTargetOutput() instanceof Tensor2D batchTarget) {
                for (int col = 0; col < batchTarget.cols(); col++) {
                    counts[classOf(batchTarget, col)]++;
                }
            } else {
                counts[classOf((Tensor1D) item.getTargetOutput())]++;
            }
        }
        return counts;
    }

    /**
     * Logs the weight and the number of samples of each class, and a warning
     * for each class without samples. Classes are named by the output labels,
     * or by their index if there is not one label per class.
     *
     * @param weights the weight of each class
     * @param samplesPerClass the number of samples of each class
     */
    private void logClassWeights(float[] weights, int[] samplesPerClass) {
        String[] labels = neuralNet.getOutputLabels();
        StringBuilder line = new StringBuilder("Class weights:");
        for (int c = 0; c < weights.length; c++) {
            String name = (labels != null && labels.length == weights.length) ? labels[c] : String.valueOf(c);
            line.append(c == 0 ? " " : ", ").append(name).append(" = ").append(Math.round(weights[c] * 100) / 100f)
                .append(" (").append(samplesPerClass[c]).append(" samples)");
            if (samplesPerClass[c] == 0) {
                LOGGER.warning("Class " + name + " has no samples in the training set.");
            }
        }
        LOGGER.info(line.toString());
    }

    /**
     * Multiplies the output errors, in place, by the weight of each sample's
     * class.
     *
     * @param outputError the output errors: of one sample, or of a batch with
     *        one column per sample
     * @param target the target of the same sample or batch
     */
    private void applyClassWeights(TensorBase outputError, TensorBase target) {
        if (outputError instanceof Tensor2D batchError) {
            Tensor2D batchTarget = (Tensor2D) target;
            for (int col = 0; col < batchError.cols(); col++) {
                float weight = classWeightValues[classOf(batchTarget, col)];
                for (int row = 0; row < batchError.rows(); row++) {
                    batchError.set(batchError.get(row, col) * weight, row, col);
                }
            }
        } else {
            outputError.multiply(classWeightValues[classOf((Tensor1D) target)]);
        }
    }

    /**
     * Returns the class of a sample: the index of the largest target, the
     * first one if several are equal, or a single target rounded to a whole
     * number.
     *
     * @param target the target of the sample
     * @return the index of the class
     */
    private static int classOf(Tensor1D target) {
        float[] values = target.getValues();
        if (values.length == 1) {
            return Math.round(values[0]);
        }
        int cls = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[cls]) cls = i;
        }
        return cls;
    }

    /**
     * Returns the class of one sample of a batch, found as in
     * {@link #classOf(Tensor1D)}. A target with a single row holds the index
     * of the class.
     *
     * @param batchTarget the targets, one column per sample
     * @param col the column of the sample, starting at 0
     * @return the index of the class
     */
    private static int classOf(Tensor2D batchTarget, int col) {
        if (batchTarget.rows() == 1) {
            return Math.round(batchTarget.get(0, col));
        }
        int cls = 0;
        for (int row = 1; row < batchTarget.rows(); row++) {
            if (batchTarget.get(row, col) > batchTarget.get(cls, col)) cls = row;
        }
        return cls;
    }

    /**
     * Notifies all listeners about training event.
     * @param type type of the training event
     * @see TrainingEvent
     */
    private void fireTrainingEvent(TrainingEvent.Type type) {
        for (TrainingListener l : listeners) {
            l.handleEvent(new TrainingEvent(this, type));
        }
//        if (type == TrainingEvent.Type.STOPPED) {
//            listeners.clear(); // remove alllisteners if training has stopped
//        }        
    }

    /**
     * Adds a listener that receives the training events. Adding the same
     * listener twice has no effect.
     *
     * @apiNote Listeners are not saved with the network, so they, and a
     * learning rate decay, are gone after the network is loaded.
     *
     * @param listener the listener
     * @throws NullPointerException if {@code listener} is {@code null}
     */
    public void addListener(TrainingListener listener) {
        Objects.requireNonNull(listener, "Training listener cannot be null!");

        synchronized(listeners) {
            if (!listeners.contains(listener)) {
                listeners.add(listener);
            }
        }
    }

    /**
     * Removes a listener.
     *
     * @param listener the listener
     */
    public synchronized void removeListener(TrainingListener listener) {
        synchronized(listeners) {        
            listeners.remove(listener);
        }
    }
    
    /**
     * Removes all listeners, including the ones the trainer added itself for
     * learning rate decay and for the Adam and AdaDelta optimizers.
     */
    public synchronized void removeAllListeners() {
        synchronized(listeners) {        
            listeners.clear();
        }
    }    

    /**
     * Returns whether the last training used batches.
     *
     * @return {@code true} if the targets of the last training set were
     *         {@code Tensor2D}
     */
    public boolean isBatchMode() {
        return batchMode;
    }

    /**
     * Has no effect on training: {@code train} chooses batch mode from the
     * targets of the training set.
     *
     * @param batchMode ignored by {@code train}
     * @return this trainer
     */
    public BackpropagationTrainer setBatchMode(boolean batchMode) {
        this.batchMode = batchMode;
        return this;
    }

    /**
     * Returns the batch size of the last training in batch mode.
     *
     * @return the number of samples per batch
     */
    public int getBatchSize() {
        return batchSize;
    }

    /**
     * Has no effect on training in batch mode: {@code train} takes the
     * batch size from the number of columns of the targets.
     *
     * @param batchSize ignored by {@code train} in batch mode
     * @return this trainer
     */
    public BackpropagationTrainer setBatchSize(int batchSize) {
        this.batchSize = batchSize;
        return this;
    }

    /**
     * Sets the momentum, used by the momentum optimizer. The default is 0.5;
     * 0.9 is common.
     *
     * @param momentum the momentum, between 0 and 1
     * @return this trainer
     */
    public BackpropagationTrainer setMomentum(float momentum) {
        this.momentum = momentum;
        return this;
    }

    /**
     * Returns the momentum.
     *
     * @return the momentum
     */
    public float getMomentum() {
        return momentum;
    }

    /**
     * Stops training after the current sample (or batch). It is safe to call
     * from a listener or from another thread.
     */
    public void stop() {
        stopTraining = true;
    }

    /**
     * Returns the training loss of the last finished epoch: the average loss
     * over the samples, measured while the weights were changing.
     *
     * @return the loss
     */
    public float getTrainingLoss() {
        return totalTrainingLoss;
    }

    
    /**
     * Returns the validation loss of the last finished epoch.
     *
     * @return the loss, or 0 without a validation set
     */
    public float getValidationLoss() {
        return valLoss;
    }

    /**
     * Returns the training accuracy of the last finished epoch (R squared for
     * regression).
     *
     * @return the accuracy
     */
    public float getTrainingAccuracy() {
        return trainAccuracy;
    }

    /**
     * Returns the validation accuracy of the last finished epoch (R squared
     * for regression).
     *
     * @return the accuracy, or 0 without a validation set
     */
    public float getValidationAccuracy() {
        return valAccuracy;
    }
    
    /**
     * Returns the current epoch, counted from 1. After training, it is the
     * number of epochs trained.
     *
     * @return the epoch
     */
    public int getCurrentEpoch() {
        return epoch;
    }

    
    /**
     * Returns the optimizer type.
     *
     * @return the optimizer type
     */
    public OptimizerType getOptimizer() {
        return optType;
    }

    /**
     * Sets the optimizer that every layer uses. The default is {@code SGD}.
     *
     * @param optimizer the optimizer type
     * @return this trainer
     * @see deepnetts.net.train.opt
     */
    public BackpropagationTrainer setOptimizer(OptimizerType optimizer) {
        this.optType = optimizer;
        return this;
    }

    /**
     * Returns the validation set.
     *
     * @return the validation set, or {@code null}
     */
    public DataSet<?> getTestSet() {
        return validationSet;
    }

    /**
     * Sets the validation set, measured after every epoch. Despite the name,
     * this is a validation set, not a test set: early stopping uses it.
     *
     * @param testSet the validation set, or {@code null} for none
     */
    public void setTestSet(DataSet<MLDataItem> testSet) {
        this.validationSet = testSet;
    }

    /**
     * Returns whether early stopping is on.
     *
     * @return whether early stopping is on
     */
    public boolean getEarlyStopping() {
        return earlyStopping;
    }

    /**
     * Turns early stopping on or off. When it is on, the trainer checks the
     * loss every {@linkplain #setCheckpointEpochs checkpoint} epochs (the
     * validation loss if there is a validation set, else the training loss).
     * If the loss fell by less than the
     * {@linkplain #setEarlyStoppingMinLossChange minimum change}
     * {@linkplain #setEarlyStoppingPatience patience} times in a row,
     * training stops. This prevents
     * <a href="https://www.deepnetts.com/cookbook/glossary/#overfitting">overfitting</a>.
     *
     * @implNote The count is not reset between calls to {@code train}. Once
     * one training has stopped early, the next one never does.
     *
     * @param earlyStopping whether to stop early
     * @return this trainer
     */
    public BackpropagationTrainer setEarlyStopping(boolean earlyStopping) {
        this.earlyStopping = earlyStopping;
        return this;
    }

    /**
     * Sets the start of the snapshot file names. A snapshot of epoch 5 is
     * saved to {@code snapshotPath + "_epoch_5.dnet"}.
     *
     * @param snapshotPath a path and file name prefix, such as
     *        {@code "snapshots/iris"}
     * @return this trainer
     */
    public BackpropagationTrainer setSnapshotPath(String snapshotPath) {
        this.snapshotPath = snapshotPath;
        return this;
    }

    /**
     * Returns the start of the snapshot file names.
     *
     * @return the path prefix
     */
    public String getSnapshotPath() {
        return snapshotPath;
    }        
    
    /**
     * Returns how often, in epochs, a snapshot is saved.
     *
     * @return the number of epochs
     */
    public int getSnapshotEpochs() {
        return snapshotEpochs;
    }

    /**
     * Sets how often, in epochs, a snapshot is saved. The default is 5.
     *
     * @param snapshotEpochs the number of epochs; must be positive; otherwise
     *        the result is unspecified
     * @return this trainer
     */
    public BackpropagationTrainer setSnapshotEpochs(int snapshotEpochs) {
        this.snapshotEpochs = snapshotEpochs;
        return this;
    }
        
    /**
     * Sets whether to save the network to a file during training, so that a
     * long training can be resumed or an earlier state recovered. Errors
     * while saving are only logged.
     *
     * @param trainingSnapshots whether to save snapshots
     * @return this trainer
     */
    public BackpropagationTrainer setTrainingSnapshots(boolean trainingSnapshots) {
        this.trainingSnapshots = trainingSnapshots;
        return this;
    }     
    
    /**
     * Returns whether snapshots are saved during training.
     *
     * @return whether snapshots are saved
     */
    public boolean createsTrainingSnaphots() {
        return trainingSnapshots;
    }

    /**
     * Returns the smallest loss decrease that early stopping counts as
     * progress.
     *
     * @return the minimum change
     */
    public float getEarlyStoppingMinLossChange() {
        return earlyStoppingMinLossChange;
    }

    /**
     * Sets the smallest loss decrease between two checks that early stopping
     * counts as progress. The default is 0.0001.
     *
     * @param earlyStoppingMinLossChange the minimum change
     * @return this trainer
     */
    public BackpropagationTrainer setEarlyStoppingMinLossChange(float earlyStoppingMinLossChange) {
        this.earlyStoppingMinLossChange = earlyStoppingMinLossChange;
        return this;
    }

    /**
     * Returns how many checks in a row without progress stop the training.
     *
     * @return the patience
     */
    public int getEarlyStoppingPatience() {
        return earlyStoppingPatience;
    }

    /**
     * Sets how many checks in a row without progress stop the training. The
     * default is 3.
     *
     * @param earlyStoppingPatience the patience; must be positive;
     *        otherwise the result is unspecified
     * @return this trainer
     */
    public BackpropagationTrainer setEarlyStoppingPatience(int earlyStoppingPatience) {
        this.earlyStoppingPatience = earlyStoppingPatience;
        return this;
    }
    
    /**
     * Returns how often, in epochs, early stopping checks the loss.
     *
     * @return the number of epochs
     */
    public int getCheckpointEpochs() {
        return checkpointEpochs;
    }

    /**
     * Sets how often, in epochs, early stopping checks the loss. The default
     * is 1, every epoch.
     *
     * @param checkpointEpochs the number of epochs; must be positive;
     *        otherwise the result is unspecified
     * @return this trainer
     */
    public BackpropagationTrainer setCheckpointEpochs(int checkpointEpochs) {
        this.checkpointEpochs = checkpointEpochs;
        return this;
    }    

    /**
     * Sets the settings found in the given properties, using the keys
     * {@link #PROP_MAX_ERROR}, {@link #PROP_MAX_EPOCHS},
     * {@link #PROP_LEARNING_RATE}, {@link #PROP_MOMENTUM},
     * {@link #PROP_BATCH_MODE}, {@link #PROP_BATCH_SIZE} and
     * {@link #PROP_OPTIMIZER_TYPE}. Missing keys leave a setting unchanged.
     * Unlike the setters, this method does not check the values.
     *
     * @param prop the settings
     * @throws IllegalArgumentException if the optimizer is not an
     *         {@link OptimizerType} name
     * @throws NumberFormatException if a number can't be parsed
     */
    public final void setProperties(Properties prop) {
        if (prop.getProperty(PROP_MAX_ERROR) != null) this.stopError = Float.parseFloat(prop.getProperty(PROP_MAX_ERROR));
        if (prop.getProperty(PROP_MAX_EPOCHS) != null) this.maxEpochs = Integer.parseInt(prop.getProperty(PROP_MAX_EPOCHS));
        if (prop.getProperty(PROP_LEARNING_RATE) != null) this.learningRate = Float.parseFloat(prop.getProperty(PROP_LEARNING_RATE));
        if (prop.getProperty(PROP_MOMENTUM) != null) this.momentum = Float.parseFloat(prop.getProperty(PROP_MOMENTUM));
        if (prop.getProperty(PROP_BATCH_MODE) != null) this.batchMode = Boolean.parseBoolean(prop.getProperty(PROP_BATCH_MODE));
        if (prop.getProperty(PROP_BATCH_SIZE) != null) this.batchSize = Integer.parseInt(prop.getProperty(PROP_BATCH_SIZE));
        if (prop.getProperty(PROP_OPTIMIZER_TYPE) != null) this.optType = OptimizerType.valueOf(prop.getProperty(PROP_OPTIMIZER_TYPE));

        // iterate properties keys?use reflection to set them?
        // see kevins solution in visrec builder
    }

    /**
     * Calculates basic evaluation metric for the given validation set.
     * For classification problems calculates accuracy, while for regression
     * problems r squared.
     * @param validationSet
     * @return 
     */
    private float calculateEvaluationMetric(DataSet<? extends MLDataItem> validationSet) {        
        EvaluationMetrics em = neuralNet.test(validationSet);
        
        if (em instanceof ClassificationMetrics)
            return em.get(EvaluationMetrics.ACCURACY); // da moze d setuje i izbaere i druge metrike tipa f1 ili sl
        else
            return em.get(EvaluationMetrics.R_SQUARED); // sta ovde staviti?
    }

    /**
     * Sets the dropout rate of every fully connected hidden layer: in
     * training, that share of the layer's outputs is set to 0 at random,
     * which reduces overfitting.
     *
     * <p>When training starts, a {@link DropoutLayer} is added after each of
     * these layers. If the network already has dropout layers, only their rate
     * is changed. A value of 0 turns dropout off.
     *
     * @param dropout the share of outputs to drop, such as 0.2
     * @return this trainer
     * @throws IllegalArgumentException if {@code dropout} is less than 0, or
     *         is 1 or more
     */
    public BackpropagationTrainer setDropout(float dropout) {
        if (!(dropout >= 0 && dropout < 1)) {
            throw new IllegalArgumentException("Dropout must be at least 0 and less than 1 : " + dropout);
        }
        this.dropout = dropout;
        return this;
    }

    /**
     * Returns the dropout rate.
     *
     * @return the dropout rate, or 0 for none
     */
    public float getDropout() {
        return dropout == NOT_SET ? 0 : dropout;
    }

    /**
     * Loads a saved trainer, with an empty list of listeners.
     *
     * @param ois the stream to read from
     * @throws ClassNotFoundException if a saved class cannot be found
     * @throws IOException if reading fails
     */
    private void readObject(ObjectInputStream ois) throws ClassNotFoundException, IOException {       
        ois.defaultReadObject();
        listeners = new ArrayList<>(); 
        //eval = new ClassifierEvaluator(); // FIX: might be also regression evalutor also, how to know?
    }        
    
    /**
     * Calculates average covergence speed for last 3, 5 and 10 epochs
     */
    private void calculateAvgConvergenceSpeed() {
        if (lossHistory.size() < 10) {
            int size = lossHistory.size();
            if (size>=3) avgConvergenceSpeeed[0] = (lossHistory.get(size-1) - lossHistory.get(size-3)) / 3.0f;
            if (size>=5) avgConvergenceSpeeed[1] = (lossHistory.get(size-1) - lossHistory.get(size-5)) / 5.0f;        
            // cim dodje do da izracunava ga u drugoj if grani
        } else {        
            avgConvergenceSpeeed[0] = (lossHistory.get(9) - lossHistory.get(7)) / 3.0f;
            avgConvergenceSpeeed[1] = (lossHistory.get(9) - lossHistory.get(5)) / 5.0f;        
            avgConvergenceSpeeed[2] = (lossHistory.get(9) - lossHistory.get(0)) / 10.0f;       
        }
    }

    /**
     * Returns whether each epoch's log line includes the convergence speed.
     *
     * @return whether extended logging is on
     */
    public boolean getExtendedLogging() {
        return extendedLogging;
    }

    /**
     * Sets whether each epoch's log line includes how fast the loss fell
     * over the last 3, 5 and 10 epochs. It has no effect with a validation
     * set.
     *
     * @param extendedLogging whether to log more
     */
    public void setExtendedLogging(boolean extendedLogging) {
        this.extendedLogging = extendedLogging;
    }
    
    // move this to interface XXXConstants ?
    
    /**
     * Property key for the stop error.
     */
    public static final String PROP_MAX_ERROR = "maxError";
    
    /**
     * Property key for the most epochs.
     */
    public static final String PROP_MAX_EPOCHS = "maxEpochs";
    
    /**
     * Property key for the learning rate.
     */
    public static final String PROP_LEARNING_RATE = "learningRate";
    
    /**
     * Property key for the momentum.
     */
    public static final String PROP_MOMENTUM = "momentum";
    
    /**
     * Property key for batch mode, which {@code train} ignores.
     */
    public static final String PROP_BATCH_MODE = "batchMode";
    
    /**
     * Property key for the batch size, which {@code train} ignores.
     */
    public static final String PROP_BATCH_SIZE = "batchSize";     
    
    /**
     * Property key for the optimizer, an {@link OptimizerType} name.
     */
    public static final String PROP_OPTIMIZER_TYPE = "optimizer";  // for mini batch

}
