
package deepnetts.util;

import deepnetts.core.DeepNetts;
import deepnetts.net.NeuralNetwork;
import deepnetts.net.layers.AbstractLayer;
import deepnetts.net.layers.Layer;
import java.util.logging.Logger;

/**
 * Logs the outputs or weights of every layer, for debugging.
 *
 * @since 4.0.0
 */
public class Debugger {
    
    static final Logger LOGGER = Logger.getLogger(DeepNetts.class.getName());
   
    /**
     * Logs the outputs of every layer, at level INFO.
     *
     * @param nnet the network
     */
    public static void printOutputs(NeuralNetwork<?> nnet) {
        LOGGER.info("Outputs");
        for(Layer layer : nnet.getLayers()) {
            LOGGER.info(layer.getOutputs().toString());
        }
    }
    
    
    /**
     * Logs the weights of every layer, at level INFO.
     *
     * @param nnet the network
     * @throws NullPointerException if a layer has no weights, such as the
     *         input layer
     */
    public static void printWeights(NeuralNetwork<?> nnet) {
        LOGGER.info("Weights");
        for(AbstractLayer layer : nnet.getLayers()) {
            LOGGER.info(layer.getWeights().toString());
        }
    }    
}
