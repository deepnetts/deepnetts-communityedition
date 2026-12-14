package deepnetts.automl;

import deepnetts.net.NeuralNetwork;
import java.util.Properties;

/**
 * Builds a new neural network from one combination of hyperparameter
 * values.
 *
 * <p>{@link HyperParameterSearch} calls the factory once for every
 * combination, so each training starts from a fresh network.
 *
 * @param <T> the type of network the factory builds
 * @apiNote {@link HyperParameterSearch#run()} casts the result to
 *          {@link deepnetts.net.FeedForwardNetwork}, so other network types
 *          do not work yet.
 * @since 4.0.0
 */
public interface NetworkFactory<T extends NeuralNetwork> {
    
       /**
        * Builds a new, untrained network.
        *
        * @param prop the values of one combination, by name; values are
        *        strings,
        *        except {@code "hiddenLayersArr"}, which is an {@code int[]}
        *        with
        *        the width of each hidden layer
        * @return the new network
        */
       public T createNeuralNetwork(Properties prop);
       
}
