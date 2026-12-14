package deepnetts.net.train;

/**
 * A model that has a trainer. Every {@link deepnetts.net.NeuralNetwork}
 * is one.
 *
 * @param <T> the type of the trainer
 * @since 4.0.0
 */
public interface TrainerProvider<T extends Trainer> {
        /**
         * Returns the trainer of this model.
         *
         * @return the trainer
         */
        public T getTrainer();
        /**
         * Sets the trainer of this model.
         *
         * @param trainer the trainer
         */
        public void setTrainer(T trainer);
}
