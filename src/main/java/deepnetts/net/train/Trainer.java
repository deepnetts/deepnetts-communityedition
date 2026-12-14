package deepnetts.net.train;

import javax.visrec.ml.data.DataSet;
import deepnetts.data.MLDataItem;


/**
 * A training algorithm: something that changes a model so that it fits
 * the given examples.
 *
 * @see BackpropagationTrainer
 * @since 4.0.0
 */
public interface Trainer {
    
        /**
         * Trains the model on the given examples.
         *
         * @param trainingSet the examples, each an input with its target output
         */
        public void train(DataSet<? extends MLDataItem> trainingSet);
}
