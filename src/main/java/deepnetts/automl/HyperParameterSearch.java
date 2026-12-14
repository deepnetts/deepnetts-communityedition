package deepnetts.automl;

import static deepnetts.automl.Parameters.HIDDEN_LAYERS;
import deepnetts.net.train.TrainingResult;
import deepnetts.core.DeepNetts;
import deepnetts.data.MLDataItem;
import deepnetts.net.FeedForwardNetwork;
import javax.visrec.ml.data.DataSet;

import deepnetts.net.NeuralNetwork;
import deepnetts.net.train.BackpropagationTrainer;
import deepnetts.net.train.TrainingListener;
import deepnetts.util.TypedProperties;
import java.util.ArrayList;
import java.util.LinkedList;
import java.util.List;
import java.util.Properties;
import java.util.Random;
import java.util.logging.Logger;
import javax.visrec.ml.eval.EvaluationMetrics;
import javax.visrec.ml.eval.Evaluator;


/**
 * Trains and evaluates one network for every combination of the given
 * hyperparameter values (grid search).
 *
 * <p>Set the data, an evaluator and a network factory, add the values to
 * try with {@link #paramValue}, {@link #paramValues} or
 * {@link #paramRange}, and call {@link #run()}. Each combination gets a
 * new network from the factory, which is trained on the training set and
 * evaluated on the test set. {@link #getResults()} then holds one
 * {@link TrainingResult} per combination. See the package description for
 * an example.
 *
 * @apiNote Pass a test set the networks were not trained on; otherwise
 *          the results reward memorizing the data.
 * @implNote Only grid search is done: {@link Range#strategy},
 *           {@link Range#randomNum}, {@link #randomSeed} and
 *           {@link SearchStrategy} have no effect.
 * @since 4.0.0
 */
public class HyperParameterSearch {

    private final Parameters params = new Parameters();
    private NeuralNetwork network; // Builder<FeedFOrwardNeuralNetwork>
    private DataSet<? extends MLDataItem> trainingSet, testSet; // maybe evaluate using validation set? or its the same

    private Evaluator<NeuralNetwork, DataSet<? extends MLDataItem>> evaluator;
    private List<Parameters.ParameterCombination> searchSpace;
    private List<TrainingResult> results = new ArrayList<>();

    private Random randomGen;

    // instead of strategy allow extending: grid, random and custom
    /**
     * Name of the grid strategy: try every combination.
     */
    public static final String GRID = "grid";
    /**
     * Name of the random strategy.
     *
     * @implNote Not used; the search is always a grid search.
     */
    public static final String RANDOM = "random";
    /**
     * Name of the divide-and-conquer strategy.
     *
     * @implNote Not used; the search is always a grid search.
     */
    public static final String DIVIDE_AND_CONQUER = "divide_and_conquer";

    private long randomSeed;
    private NetworkFactory<?> networkFactory;
    private TrainingListener trainingListener;
    
    private static final Logger LOGGER = Logger.getLogger(DeepNetts.class.getName());

    /**
     * Creates an empty search.
     */
    public HyperParameterSearch() {

    }

    /**
     * Sets the data each network is trained on.
     *
     * @param trainingSet the training set
     * @return this search
     */
    public HyperParameterSearch trainingSet(DataSet trainingSet) {
        this.trainingSet = trainingSet;
        return this;
    }
    
    /**
     * Sets the data each trained network is evaluated on.
     *
     * @param testSet the test set
     * @return this search
     */
    public HyperParameterSearch testSet(DataSet testSet) {
        this.testSet = testSet;
        return this;
    }    
    
    /**
     * Sets the evaluator that measures each trained network on the test set.
     *
     * @param evaluator the evaluator, for example a
     *        {@link deepnetts.eval.ClassifierEvaluator}
     * @return this search
     */
    public HyperParameterSearch evaluator(Evaluator<NeuralNetwork, DataSet<? extends MLDataItem>> evaluator) {
        this.evaluator = evaluator;
        return this;
    }
    
    /**
     * Sets a listener that gets the training events of every network.
     *
     * @param trainingListener the listener, or {@code null} for none
     * @return this search
     */
    public HyperParameterSearch trainingListener(TrainingListener trainingListener) {
        this.trainingListener = trainingListener;
        return this;
    }    
   
    private Float[] divNconqValuesForFloatRange(Float min, Float max) {
        List<Float> values = new LinkedList<>();
        divideAndConquerFloatRange(min, max, values);
        return values.toArray(new Float[0]);
    }
    
    private void divideAndConquerFloatRange(Float min, Float max, List<Float> values) {        
        if (max-min < min) return;
        
        Float mid = min + (max-min)/2;
        values.add(mid);
        
        divideAndConquerFloatRange(min, mid, values);
        divideAndConquerFloatRange(mid, max, values);
    }    
    
    private Integer[] divNconqValuesForIntRange(Integer min, Integer max) {
        List<Integer> values = new LinkedList<>();
        divideAndConquerIntRange(min, max, values);
        return values.toArray(new Integer[0]);
    }
    
    private void divideAndConquerIntRange(Integer min, Integer max, List<Integer> values) {
        
        if (max-min <5) return;
        
        Integer mid = min + (max-min)/2;
        values.add(mid);
        
        divideAndConquerIntRange(min, mid, values);
        divideAndConquerIntRange(mid, max, values);
    }
    
    
    /**
     * Returns an array of float values given the specified range and step.
     * 
     * @param min
     * @param max
     * @param step
     * @return 
     */
    private Float[] valuesForFloatRange(Float min, Float max, Float step) {
            int length =(int)((max-min)/step) + 1;
            
            Float[] values = new Float[length];
            for(int i=0; i<values.length; i++ ) {
                values[i] = min + i * step;
            }   
            
            return values;
    }
    
    private Integer[] valuesForIntRange(Integer min, Integer max, Integer step) {
            int length = (max-min)/step + 1;
            
            Integer[] values = new Integer[length];
            for(int i=0; i<values.length; i++ ) {
                values[i] = min + i * step;
            }       
            
            return values;
    }    
    
    private Integer[] randomValuesForIntRange(Integer min, Integer max, int num) {
            Integer[] values = new Integer[num];    //podeli ovo kako treba i dodaj 1 ako je nedeljivo
            for(int i=0; i<values.length; i++ ) {
                values[i] = min + randomGen.nextInt(max-min);
            }       
            
            return values;
    }    
    
    private Float[] randomValuesForFloatRange(Float min, Float max, int num) {
            Float[] values = new Float[num];    //podeli ovo kako treba i dodaj 1 ako je nedeljivo
            for(int i=0; i<values.length; i++ ) {
                values[i] = min + randomGen.nextFloat() * (max-min);
            }       
            
            return values;
    }        

    /**
     * Sets one fixed value for a hyperparameter.
     *
     * @param <T> the type of the value
     * @param name the name, for example {@link Parameters#STOP_EPOCHS}
     * @param value the value
     * @return this search
     */
    public <T> HyperParameterSearch paramValue(String name, T value) {        
        params.add(name, value);
        return this;
    }    
    
    /**
     * Sets the values to try for a hyperparameter.
     *
     * @param <T> the type of the values
     * @param name the name, for example {@link Parameters#OPTIMIZER}
     * @param values the values; must not be empty, otherwise the result is
     *        unspecified
     * @return this search
     */
    public <T> HyperParameterSearch paramValues(String name, List<T> values) {        
        params.add(name, values);
        return this;
    }

    
    // u sub clasama definisi kako ce da uzorkuje vrednosti iz opsega
    // todo - remove strategy param, and put it somewhere else in subclases of somethong, get rid of conditional logic
    /**
     * Sets the values to try for a hyperparameter as a range: min,
     * min + step, min + 2 &times; step, ... up to max.
     *
     * <p>Example: {@code Range.of(4, 16, 4)} tries 4, 8, 12 and 16.
     *
     * @param <T> the type of the values
     * @param name the name, for example {@link Parameters#LEARNING_RATE}
     * @param range the range; min, max and step must all be {@code Integer}
     *        or all {@code Float}, otherwise nothing is added
     * @return this search
     * @throws ArithmeticException if an integer step is 0
     * @throws NegativeArraySizeException if max is less than min by more than
     *         one step
     * @implNote A float range can miss its max because of rounding:
     *           {@code Range.of(0.1f, 0.7f, 0.2f)} gives 0.1, 0.3 and 0.5
     *. A range without a step, or with mixed or
     *           {@code double} values, is silently skipped.
     */
    public <T> HyperParameterSearch paramRange(String name, Range<T> range) {        
          randomGen = new Random(randomSeed);// ne uvek...
        String searchStrategy = GRID;
        // integer grid
        if ((range.getMin() instanceof Integer) && (range.getMax() instanceof Integer) && (range.getStep() instanceof Integer)){            
            if (searchStrategy.equals(GRID)) {
                Integer[] values = valuesForIntRange((Integer)range.getMin(), (Integer)range.getMax(), (Integer)range.getStep());
                params.add(name, values);
            } else if (searchStrategy.equals(RANDOM)) { // seed num values
                int num = 5;
                Integer[] values = randomValuesForIntRange((Integer)range.getMin(), (Integer)range.getMax(), num);
                params.add(name, values);
            } else if (searchStrategy.equals(DIVIDE_AND_CONQUER)) {
                Integer[] values = divNconqValuesForIntRange((Integer)range.getMin(), (Integer)range.getMax());
                params.add(name, values);                
            }
        } else if ((range.getMin() instanceof Float) && (range.getMax() instanceof Float) && (range.getStep() instanceof Float)){ 
          // float grid
            // ovaj preskoci verovatno zbog stepa
            if (searchStrategy.equals(GRID)) {
              Float[] values = valuesForFloatRange((Float)range.getMin(), (Float)range.getMax(), (Float)range.getStep());            
               params.add(name, values);
            } else if (searchStrategy.equals(RANDOM)) { // seed num values
                int num = range.getRandomNum();
                Float[] values = randomValuesForFloatRange((Float)range.getMin(), (Float)range.getMax(), num);    
                params.add(name, values);
            } else if (searchStrategy.equals(DIVIDE_AND_CONQUER)) {
                Float[] values = divNconqValuesForFloatRange((Float)range.getMin(), (Float)range.getMax());  
                params.add(name, values);                
            }            
        }        

        return this;
    }
    
    /**
     * Returns the hyperparameters and the values to try.
     *
     * @return the parameters
     */
    public Parameters getParameters() {
        return params;
    }

    /**
     * Returns the network of this search.
     *
     * @return {@code null}: the search does not keep a network
     * @implNote Use {@link #getResults()} to find the best combination and
     *           build that network again with the factory.
     */
    public final NeuralNetwork getNetwork() {
        return network;
    }

    /**
     * Returns the training set.
     *
     * @return the training set, or {@code null} if not set
     */
    public final DataSet<?> getTrainingSet() {
        return trainingSet;
    }

    /**
     * Returns the evaluator.
     *
     * @return the evaluator, or {@code null} if not set
     */
    public final Evaluator<NeuralNetwork, DataSet<? extends MLDataItem>> getEvaluator() {
        return evaluator;
    }
    
    

    /**
     * Trains and evaluates one network for every combination.
     *
     * <p>The training set, test set, evaluator and network factory must be
     * set; otherwise the result is unspecified. Results are added to
     * {@link #getResults()}; nothing is returned.
     *
     * @implNote A parameter {@code "hiddenLayer_k"} with k greater than
     *           {@link Parameters#HIDDEN_LAYERS} is left out, and a missing one
     *           makes the layer width 0, which fails when the network is built
     *. Results of an earlier run stay in the list.
     */
    public void run() {      
        searchSpace = params.createSearchSpace();
        
        //printSearchSpace();
                   
        for (Parameters.ParameterCombination paramComb : searchSpace) {   // for each parameter combination
            Properties prop = paramComb.getAsProperties();
                                
            // create hidden layers param for factory
            int[] hiddenLayersArr = generateHiddenLayers(prop); // generisi ovde hidden layers i posalji ga factoriju, tj. ubaci u prop
            prop.put("hiddenLayersArr", hiddenLayersArr);
            
            // ovde iteriraj hiddenLayers i za svaki pozovi factory, da li se to moze prebaciti u search space?
            
            // create a new instance of neural network with specified properties
            FeedForwardNetwork neuralNet = (FeedForwardNetwork) networkFactory.createNeuralNetwork(prop);
            // ovo mora da bude kongigurabilno da moze i za konvlucione

            // set training parameters
            BackpropagationTrainer trainer = neuralNet.getTrainer();
            if (trainingListener !=null) {
                trainer.addListener(trainingListener);
            }
            
            LOGGER.info("Param combination:" + paramComb);
            trainer.train(trainingSet);
            
            if (trainingListener !=null) {
                trainer.removeListener(trainingListener);
            }
                                
            EvaluationMetrics em = evaluator.evaluate(neuralNet, testSet);                       
            TrainingResult result = new TrainingResult(prop, trainer.getCurrentEpoch(), trainer.getTrainingLoss(), em);
            
            results.add(result); // ovde cuvam rezultate svih treninga na kraju bi trebalo vratiti i statistiku pored konkretnih vrednoosti
        }      
        //LOGGER.info(results); // a mogu i da ih ispisem pomocu loggera
    }

    /**
     * Returns the combinations of the last {@link #run()}.
     *
     * @return the combinations, or {@code null} before the first run
     */
    public List<Parameters.ParameterCombination> getSearchSpace() {
        return searchSpace;
    }

    /**
     * Returns one result per trained combination, in training order.
     *
     * <p>Each result holds the combination's values
     * ({@link TrainingResult#getProperties()}), the number of epochs, the
     * final training loss and the test metrics.
     *
     * @return the live list of results
     */
    public List<TrainingResult> getResults() {
        return results;
    }
    // dodaj getBestModel()  u odnosu na zadaru metriku
    
    /**
     * Sets the seed for random sampling of ranges.
     *
     * @param randomSeed the seed
     * @return this search
     * @implNote Has no effect, because ranges are not sampled randomly.
     */
    public HyperParameterSearch randomSeed(long randomSeed) {
        this.randomSeed = randomSeed;
        return this;
    }

    /**
     * Sets the factory that builds a network for each combination.
     *
     * @param networkFactory the factory, usually a
     *        {@link FeedForwardNetworkFactory}
     * @return this search
     */
    public HyperParameterSearch networkFactory(NetworkFactory<?> networkFactory) {
        this.networkFactory = networkFactory;    
        return this;
    }

    private int[] generateHiddenLayers(Properties params) {
        TypedProperties tprop = new TypedProperties(params);        
        int hiddenLayers=0; // ovo je ako ima jedan skriveni sloj sa zadatim brojem neurona. ako je ovo iznad jedna vrednost onda i ovo max ne trebada bud etu vec da bude lista vrednostu param
           
        if (tprop.containsKey(HIDDEN_LAYERS) )
            hiddenLayers = tprop.getInt(HIDDEN_LAYERS);        
        
        int[] hiddenLayersArr = new int[hiddenLayers];
        
        for(int i=0; i<hiddenLayers; i++) {
            if (tprop.containsKey("hiddenLayer_"+(i+1)))
                hiddenLayersArr[i] = tprop.getInt("hiddenLayer_"+(i+1));                    
        }               
        
        return hiddenLayersArr;
    }

    private void printSearchSpace() {
        // List<Parameters.ParameterCombination> searchSpace
        for(Parameters.ParameterCombination combination : searchSpace) {
            System.out.println(combination);
        }
    }
    
}
