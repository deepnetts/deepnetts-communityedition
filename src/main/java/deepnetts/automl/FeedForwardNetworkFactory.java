package deepnetts.automl;

import deepnetts.net.FeedForwardNetwork;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.loss.LossType;
import deepnetts.net.train.BackpropagationTrainer;
import static deepnetts.automl.Parameters.*;
import deepnetts.net.train.opt.OptimizerType;
import deepnetts.util.TypedProperties;
import java.util.Properties;


/**
 * Builds a {@link FeedForwardNetwork} for each combination of a
 * {@link HyperParameterSearch}.
 *
 * <p>Settings that stay the same in every combination (inputs, outputs,
 * loss, output activation) are set on the factory. Hidden layers and
 * training settings come from the combination:
 * <table class="striped">
 * <caption>Names the factory reads</caption>
 * <thead><tr><th scope="col">Name</th><th scope="col">Sets</th></tr></thead>
 * <tbody>
 * <tr><th scope="row">{@code "hiddenLayersArr"}</th>
 * <td>One fully connected hidden layer per element, with that width;
 * the search makes it from {@link Parameters#HIDDEN_LAYERS} and
 * {@code "hiddenLayer_1"}, {@code "hiddenLayer_2"}, ...</td></tr>
 * <tr><th scope="row">{@link Parameters#LEARNING_RATE}</th>
 * <td>Learning rate</td></tr>
 * <tr><th scope="row">{@link Parameters#MAX_ERROR}</th>
 * <td>Stop error</td></tr>
 * <tr><th scope="row">{@link Parameters#STOP_EPOCHS}</th>
 * <td>Maximum number of epochs</td></tr>
 * <tr><th scope="row">{@link Parameters#OPTIMIZER}</th>
 * <td>Optimizer, by name, for example {@code "adam"}</td></tr>
 * <tr><th scope="row">{@link Parameters#MOMENTUM}</th>
 * <td>Momentum, only when the optimizer is {@code "momentum"}</td></tr>
 * </tbody>
 * </table>
 * Any other name is ignored. Names that are left out keep the
 * {@link deepnetts.net.train.BackpropagationTrainer} defaults.
 *
 * @apiNote Set {@link Parameters#MAX_ERROR}: the default stop error 0.01
 *          can end a training after a few epochs.
 * @implNote The hidden layers always use ReLU, whatever
 *           {@link #setHiddenActivation} says.
 * @since 4.0.0
 */
public class FeedForwardNetworkFactory implements NetworkFactory<FeedForwardNetwork> {
    //  kako bi bilo da ovaj uzima konkretne parameter koji se setuju
    // i da ima create metod koji setuje donamicke arameter kroz buider
    // i da se ovaj prosledjuje HyperPraamterSearchu - odlicno
    private int numInputs, numOutputs;
    private LossType lossType=LossType.MEAN_SQUARED_ERROR;
    private ActivationType hiddenActivation = ActivationType.TANH;
    private ActivationType outputActivation = ActivationType.LINEAR;
    
    // gde, kako i kada setovati ove?
    
    /**
     * Builds a new network: an input layer, the hidden layers, and an
     * output layer.
     *
     * @param params the values of one combination, as described in the
     *        class comment
     * @return the new network
     * @throws deepnetts.util.DeepNettsException if the number of inputs or
     *         outputs was not set, or a hidden layer width is 0
     */
    @Override
    public FeedForwardNetwork createNeuralNetwork(Properties params) { // prosledi samo propertije koji se menjaju kako proslediti fiksne propertije
        // imamo fiksne i varijabilne parametre
        // ali nemam jos ovde podrsku za vise skrivenih slojeva...
        
        TypedProperties tprop = new TypedProperties(params);   

        int[] hiddenLayersArr = tprop.getIntArray("hiddenLayersArr"); // svaki element sadrzi broj neurona u odgovarajucem skrivenom layeru
        
        // hidden neurons je int[] - nak budu intovi razdvojeni zarezm
        FeedForwardNetwork.Builder builder =  FeedForwardNetwork.builder()
                                                    .addInputLayer(numInputs)   // ovde treba setings za skrivene neuone
                                                    //.addFullyConnectedLayer(hiddenNeurons, hiddenActivation) // ovde ubaci hiddenLayers
                                                    .addHiddenFullyConnectedLayers(hiddenLayersArr) // ovde ubaci hiddenLayers
                                                    .addOutputLayer(numOutputs, outputActivation)
                                                    .hiddenActivationFunction(hiddenActivation)
                                                    .lossFunction(lossType); 
        
        FeedForwardNetwork network = builder.build();
        // iteriraj properties i setuj hidden neurone i backpropagation
        BackpropagationTrainer trainer = network.getTrainer();
        // a gde mu setuju lr i momentum trebalo bi ovde???
        if (tprop.containsKey(MAX_ERROR) ) // proveri kako se ponasa kada je dat samo jedan parametar
            trainer.setStopError(tprop.getFloat(MAX_ERROR));
        
        if (tprop.containsKey(STOP_EPOCHS) )
            trainer.setStopEpochs(tprop.getInt(STOP_EPOCHS));
        
        if (tprop.containsKey(LEARNING_RATE)) 
            trainer.setLearningRate(tprop.getFloat(LEARNING_RATE));        
        
        if (tprop.containsKey(OPTIMIZER))
            trainer.setOptimizer(OptimizerType.valueOf(tprop.getString(OPTIMIZER).toUpperCase()));          
               
        if (MOMENTUM.equalsIgnoreCase(tprop.getString(OPTIMIZER))) {
            if (tprop.containsKey(MOMENTUM))
                trainer.setMomentum(tprop.getFloat(MOMENTUM));
        }

         return network;
    }
    

    /**
     * Sets the number of inputs, the width of the input layer.
     *
     * @param numInputs the number of inputs; must be positive
     */
    public void setNumInputs(int numInputs) {
        this.numInputs = numInputs;
    }

    /**
     * Sets the number of outputs, the width of the output layer.
     *
     * @param numOutputs the number of outputs; must be positive
     */
    public void setNumOutputs(int numOutputs) {
        this.numOutputs = numOutputs;
    }

    /**
     * Sets the loss function.
     *
     * @param lossType the loss function; mean squared error by default
     */
    public void setLossType(LossType lossType) {
        this.lossType = lossType;
    }

    /**
     * Sets the activation function of the hidden layers.
     *
     * @param hiddenActivation the activation function; tanh by default
     * @implNote The value is ignored: the hidden layers always use ReLU.
     */
    public void setHiddenActivation(ActivationType hiddenActivation) {
        this.hiddenActivation = hiddenActivation;
    }
    
    /**
     * Sets the activation function of the output layer.
     *
     * @param outputActivation the activation function; linear by default
     */
    public void setOutputActivation(ActivationType outputActivation) {
        this.outputActivation = outputActivation;
    }    
    
}
