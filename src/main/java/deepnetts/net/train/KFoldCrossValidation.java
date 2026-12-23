package deepnetts.net.train;

import deepnetts.core.DeepNetts;
import deepnetts.data.ImageSet;
import deepnetts.data.TabularDataSet;
import deepnetts.eval.ClassifierEvaluator;
import javax.visrec.ml.eval.Evaluator;
import javax.visrec.ml.eval.EvaluationMetrics;
import deepnetts.net.NeuralNetwork;
import javax.visrec.ml.data.DataSet;
import deepnetts.eval.RegresionEvaluator;
import deepnetts.data.MLDataItem;
import deepnetts.util.DeepNettsException;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.ObjectStreamClass;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Properties;
import java.util.logging.Logger;

/**
 * K-fold cross-validation: an estimate of how well a network will do on
 * new data, more reliable than one validation set.
 *
 * <p>The data is split into {@code k} parts (folds). The network is
 * trained {@code k} times, each time on {@code k - 1} folds, and
 * evaluated on the fold it didn't see. Every sample is used for
 * validation exactly once.
 *
 * <pre>{@code
 * KFoldCrossValidation cv = KFoldCrossValidation.builder()
 *         .model(net)                      // copied, not trained
 *         .trainingSet(dataSet)
 *         .numSplits(5)
 *         .evaluator(new ClassifierEvaluator())
 *         .build();
 * cv.run();
 * EvaluationMetrics average = cv.getMacroAverage();
 * NeuralNetwork best = cv.getBestNetwork();
 * }</pre>
 *
 * @implNote The fold sizes are rounded down to whole percent: with 3
 * folds each is 33% and 1% of the data is never used; with 6 folds
 * {@code run} throws {@code IllegalArgumentException}. Use 2, 4, 5 or 10
 * folds.
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#evaluation">Glossary: evaluation</a>
 * @since 4.0.0
 */
public class KFoldCrossValidation {
    /*
     * https://svn.code.sf.net/p/java-ml/code/trunk/src/net/sf/javaml/classification/evaluation/CrossValidation.java
     * http://scikit-learn.org/stable/modules/cross_validation.html#stratified-k-fold
     */
    /**
     * The number of folds.
     */
    private int numSplits; //number of folds
    
    /**
     * The network to copy for each fold.
     */
    private NeuralNetwork neuralNetwork; // arhitektura neuronske mreze

    /**
     * All the data, to split into folds.
     */
    private DataSet<?> trainingSet;
  
    /**
     * Measures each trained network on its validation fold.
     */
    private Evaluator<NeuralNetwork, DataSet<? extends MLDataItem>> evaluator; // mogao bi u logu da ispisuje rezultate evaluacije kao json    
      
    /**
     * The trained network of each fold.
     */
    private List<NeuralNetwork> trainedNetworks; // list of trained networks - one for each validation fold
    /**
     * The result of each fold.
     */
    private List<TrainingResult> trainingResults;
    /**
     * The metrics of each fold.
     */
    private List<EvaluationMetrics> evaluationResults;
    /**
     * The best fold's metrics, and the average over all folds.
     */
    private EvaluationMetrics bestResult, macroAverage;
    /**
     * The network of the best fold.
     */
    private NeuralNetwork bestNetwork;    
    /**
     * A listener added to each fold's training, or {@code null}.
     */
    private TrainingListener trainingListener;
    /**
     * The index of the best fold.
     */
    private int bestIdx;    
    
      private static final Logger LOGGER = Logger.getLogger(DeepNetts.class.getName());

    // TODO: set metric using builder, use default if not set
    
    // TODO: repeat koliko puta da ponovi krosvalidaciju sa ralicitim podelama data set

    // prevent instantiation using constructor, allow only using builder
    /**
     * Creates an empty instance. Use {@link #builder()}.
     */
    private KFoldCrossValidation() {
    }

    
    /**
     * Runs the cross-validation: trains one copy of the network per fold and
     * evaluates it.
     *
     * <p>The best fold is the one with the highest F1 score for a classifier
     * evaluator, or the highest R squared otherwise.
     *
     * @throws ClassCastException if the data set is neither a
     *         {@code TabularDataSet} nor an {@code ImageSet}
     * @throws DeepNettsException if the network can't be copied, for example
     *         because one of its layers is not serializable
     * @throws NullPointerException if the model, data or evaluator was not
     *         set
     */
    public void run() {
        // split the training set into folds
        DataSet[] folds = (DataSet[]) trainingSet.split(numSplits);
        
        // init internal structures for storing results
        trainedNetworks = new ArrayList<>();
        trainingResults = new ArrayList<>();
        evaluationResults = new ArrayList<>();
        
        // at the end this will point to best network for the specified eval metric
        bestIdx = -1;
        
        // Evaluation metric to use for comparison
        String metric;
        if (evaluator instanceof ClassifierEvaluator) {
            metric = EvaluationMetrics.F1SCORE;
        } else {
            metric = EvaluationMetrics.R_SQUARED;
        }        
               
        LOGGER.info("Running KFold Crossvalidation with "+numSplits+" folds");
        
        DataSet<? extends MLDataItem> trainingFolds=null;
        
        // create training and validation sets from folds
        for (int valFoldIdx = 0; valFoldIdx < numSplits; valFoldIdx++) { // val fold idx
            DataSet validationFold = folds[valFoldIdx]; // why only tabular data set?
            // TODO: add support for image data sets
            if (trainingSet instanceof TabularDataSet) {
                TabularDataSet tabTrainingFolds = new TabularDataSet(((TabularDataSet)trainingSet).getNumInputs(), ((TabularDataSet)trainingSet).getNumOutputs());
                tabTrainingFolds.setColumnNames(((TabularDataSet)trainingSet).getColumnNames());

                for (int trainFoldIdx = 0; trainFoldIdx < numSplits; trainFoldIdx++) {
                    if (trainFoldIdx == valFoldIdx) continue;
                    tabTrainingFolds.addAll(folds[trainFoldIdx]);
                }
                trainingFolds = tabTrainingFolds;
            } else {
                //throw new NotImplementedException("Support sor this type of data set is not yet implemented");
                ImageSet imgTrainingFolds = new ImageSet(((ImageSet)trainingSet).getImageWidth(), ((ImageSet)trainingSet).getImageHeight());
                imgTrainingFolds.setAsTargetColumns(trainingSet.getTargetColumnsNames());

                for (int trainFoldIdx = 0; trainFoldIdx < numSplits; trainFoldIdx++) {
                    if (trainFoldIdx == valFoldIdx) continue;
                    imgTrainingFolds.addAll(folds[trainFoldIdx]);                
                }
                trainingFolds = imgTrainingFolds;
            }

            // clone the original network each time before training - create a new instace that will be added to trainedNetworks
            NeuralNetwork<BackpropagationTrainer> currentNeuralNet = deepCopy(this.neuralNetwork); // ovde bi morao traineru da prosledjuje kloniranu mrezu
            BackpropagationTrainer trainer = currentNeuralNet.getTrainer();
            if (trainingListener != null) { // add training listener only if it has been externaly set to this KFoldCrossValidation object
                trainer.addListener(trainingListener);
            }

            LOGGER.info("Training using validation fold "+(valFoldIdx+1)+" of "+numSplits);
             
            trainer.train(trainingFolds);
            trainedNetworks.add(currentNeuralNet);
            trainer.removeListener(trainingListener);
            
            EvaluationMetrics em = evaluator.evaluate(currentNeuralNet, validationFold);
            evaluationResults.add(em);
            Properties prop = new Properties();
            prop.put("fold", valFoldIdx);
            TrainingResult trainRes = new TrainingResult(prop, trainer.getCurrentEpoch(), trainer.getTrainingLoss(), em);
            trainingResults.add(trainRes);

            // uporedi tekuci rezultat sa best - proveri samo jos ovo ali deluje dobro!
            if (isBetter(em, bestResult, metric)) {
                bestIdx = trainedNetworks.indexOf(currentNeuralNet);
                bestResult = em;
            }
        }
        
        bestNetwork = trainedNetworks.get(bestIdx);
                    
        if (evaluator instanceof ClassifierEvaluator) {
            macroAverage = ClassifierEvaluator.macroAverage(evaluationResults);
        } else {
            macroAverage = RegresionEvaluator.macroAverage(evaluationResults); // 
        }
        
        // da se sve loguje i da na kraju poziva save lsitener za sve treninge sa putanjom gde da ih snima. Traineru da kaci listener/funkciju Consumer ili FUnction 
                             
    }

    /**
     * Returns a new builder, the only way to create this class.
     *
     * @return a new builder
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * Returns a deep copy of the given object, made by writing it with Java
     * serialization and reading it back. Each fold trains its own copy, so
     * the original network does not change.
     *
     * <p>Transient fields, such as training listeners, are not copied.
     *
     * @param <T> the type of the object
     * @param original the object to copy
     * @return the copy
     * @throws DeepNettsException if the object, or something it refers to,
     *         can't be written or read back
     * @throws NullPointerException if {@code original} is {@code null}
     * @implNote Classes are looked up in the class loader of the object's own
     *           class, then in the thread's context class loader. The second
     *           one finds layer classes of your own that Deep Netts does not
     *           see, as in some application servers.
     */
    private static <T extends Serializable> T deepCopy(T original) {
        try {
            byte[] bytes = toBytes(original);
            return fromBytes(bytes, original.getClass().getClassLoader());
        } catch (IOException | ClassNotFoundException e) {
            throw new DeepNettsException("Could not copy the network", e);
        }
    }

    /**
     * Writes an object with Java serialization.
     *
     * @param object the object to write
     * @return the serialized object
     * @throws IOException if the object, or something it refers to, is not
     *         serializable
     */
    private static byte[] toBytes(Serializable object) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (ObjectOutputStream out = new ObjectOutputStream(bytes)) {
            out.writeObject(object);
        }
        return bytes.toByteArray();
    }

    /**
     * Reads an object written by {@link #toBytes(Serializable)}. The cast to
     * {@code T} is not checked.
     *
     * @param <T> the type of the object
     * @param bytes the serialized object
     * @param loader the class loader to look for classes in first
     * @return the object
     * @throws ClassNotFoundException if a class of the object is not found
     * @throws IOException if reading fails
     */
    @SuppressWarnings("unchecked")
    private static <T> T fromBytes(byte[] bytes, ClassLoader loader)
            throws IOException, ClassNotFoundException {
        try (ObjectInputStream in = new LoaderObjectInputStream(
                new ByteArrayInputStream(bytes), loader)) {
            return (T) in.readObject();
        }
    }

    /**
     * An object stream that looks for classes in a given class loader first,
     * and then in the thread's context class loader. An ordinary
     * {@link ObjectInputStream} chooses the loader itself, from the code that
     * is calling it, and can miss both.
     */
    private static final class LoaderObjectInputStream extends ObjectInputStream {

        /**
         * The class loader to look in first.
         */
        private final ClassLoader loader;

        /**
         * Creates a stream that reads from the given stream.
         *
         * @param in the stream with the serialized object
         * @param loader the class loader to look in first
         * @throws IOException if the start of the stream can't be read
         */
        LoaderObjectInputStream(InputStream in, ClassLoader loader) throws IOException {
            super(in);
            this.loader = loader;
        }

        /**
         * Finds a class in this stream's class loader, then in the thread's
         * context class loader, and then as an ordinary
         * {@link ObjectInputStream} does. The last step is also what finds
         * primitive types, such as {@code int}.
         *
         * @param desc the description of the class in the stream
         * @return the class
         * @throws ClassNotFoundException if none of them finds the class
         * @throws IOException if reading fails
         */
        @Override
        protected Class<?> resolveClass(ObjectStreamClass desc)
                throws IOException, ClassNotFoundException {
            try {
                return Class.forName(desc.getName(), false, loader);
            } catch (ClassNotFoundException e) {
                try {
                    return Class.forName(desc.getName(), false,
                            Thread.currentThread().getContextClassLoader());
                } catch (ClassNotFoundException e2) {
                    return super.resolveClass(desc);
                }
            }
        }
    }

    /**
     * Returns whether {@code em} beats the best result so far.
     */
    private boolean isBetter(EvaluationMetrics em, EvaluationMetrics bestResult, String metricName) {
        if (bestResult==null) return true;
        if (em.get(metricName) > bestResult.get(metricName)) {
            return true;
        } else {
            return false;
        }
    }

    /**
     * Returns the metrics of the best fold.
     *
     * @return the metrics, or {@code null} before {@link #run()}
     */
    public EvaluationMetrics getBestResult() {
        return bestResult;
    }

    /**
     * Returns each metric averaged over all folds, the main result of
     * cross-validation.
     *
     * @return the average metrics, or {@code null} before {@link #run()}
     */
    public EvaluationMetrics getMacroAverage() {
        return macroAverage;
    }
        
    /**
     * Returns the trained network of the best fold.
     *
     * @return the network, or {@code null} before {@link #run()}
     */
    public NeuralNetwork getBestNetwork() {
        return bestNetwork;
    }

    /**
     * Returns one result per fold, in fold order. Each has the fold number as
     * the {@code "fold"} property.
     *
     * @return the results, or {@code null} before {@link #run()}
     */
    public List<TrainingResult> getTrainingResults() {
        return trainingResults;
    }

    /**
     * Returns the listener added to each fold's training.
     *
     * @return the listener, or {@code null}
     */
    public TrainingListener getTrainingListener() {
        return trainingListener;
    }

    /**
     * Sets up a {@link KFoldCrossValidation}. The model, training set,
     * number of folds and evaluator are all required.
     */
    public static class Builder {

        KFoldCrossValidation kFoldCV = new KFoldCrossValidation();

        /**
         * Sets the number of folds.
         *
         * @param numSplits the number of folds, at least 2
         * @return this builder
         */
        public Builder numSplits(int numSplits) {
           kFoldCV.numSplits = numSplits;
           return this;
        }

        /**
         * Sets the network. Each fold trains a copy, with the same settings and
         * starting weights; the given network itself is not trained.
         *
         * @param neuralNet the network, with its trainer set up
         * @return this builder
         */
        public Builder model(NeuralNetwork neuralNet) {
            kFoldCV.neuralNetwork = neuralNet;
            return this;
        }

        // training set, add test set
        /**
         * Sets the data to split into folds.
         *
         * @param dataSet a {@code TabularDataSet} or an {@code ImageSet}
         * @return this builder
         */
        public Builder trainingSet(DataSet dataSet) {
            kFoldCV.trainingSet = dataSet;
            return this;
        }          

        /**
         * Sets the evaluator, such as {@code ClassifierEvaluator} or
         * {@code RegresionEvaluator}.
         *
         * @param evaluator the evaluator
         * @return this builder
         */
        public Builder evaluator(Evaluator<NeuralNetwork, DataSet<? extends MLDataItem>> evaluator) {
            kFoldCV.evaluator = evaluator;
            return this;
        }
        
        /**
         * Sets a listener to add to each fold's training, for example to show
         * progress.
         *
         * @param trainingListener the listener
         * @return this builder
         * @throws NullPointerException if {@code trainingListener} is
         *         {@code null}
         */
        public Builder trainingListener(TrainingListener trainingListener) {            
            kFoldCV.trainingListener = Objects.requireNonNull(trainingListener, "TrainingListener must not be Null!");
            return this;            
        }        
        
        /**
         * Returns the cross-validation, ready to
         * {@link KFoldCrossValidation#run()}.
         *
         * @return the cross-validation
         */
        public KFoldCrossValidation build() {
            return kFoldCV;
        }

    }
    
}
