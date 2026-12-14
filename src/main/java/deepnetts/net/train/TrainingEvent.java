package deepnetts.net.train;

/**
 * Something that happened during training, sent to every
 * {@link TrainingListener}. It has a type and the trainer that sent it,
 * where you read the current epoch, loss and accuracy.
 *
 * <p>For a training of {@code E} epochs over {@code N} samples (or
 * batches), the trainer sends {@code STARTED} once, then per epoch
 * {@code EPOCH_STARTED}, {@code N} times {@code ITERATION_FINISHED} and
 * {@code EPOCH_FINISHED}, and {@code STOPPED} once at the end.
 *
 * @since 4.0.0
 */
public final class TrainingEvent {
    /* Add generic T extends Trainer instead of BackpropagationTrainer */
    
    /**
     * The trainer that sent this event.
     */
    private final BackpropagationTrainer source;
    /**
     * The type of this event.
     */
    private final Type type;

    /**
     * The types of training event.
     */
    public static enum Type {
        /**
         * Training started.
         */
        STARTED, 
        
        /**
         * Training ended, for any reason.
         */
        STOPPED,
        
        /**
         * An epoch started.
         */
        EPOCH_STARTED,        
        
        /**
         * An epoch finished. The trainer's loss and accuracy are now the values
         * for this epoch.
         */
        EPOCH_FINISHED,
        
        /**
         * Not sent by {@link BackpropagationTrainer}.
         */
        MINI_BATCH,
        
        /**
         * One sample, or one batch in batch mode, was processed and the weights
         * were changed.
         */
        ITERATION_FINISHED;
    }

    /**
     * Creates an event.
     *
     * @param source the trainer that sends it
     * @param type the type of the event
     */
    public TrainingEvent(final BackpropagationTrainer source, final Type type) {
        this.source = source;
        this.type = type;
    }

    /**
     * Returns the trainer that sent this event.
     *
     * @return the trainer
     */
    public BackpropagationTrainer getSource() {
        return source;
    }

    /**
     * Returns the type of this event.
     *
     * @return the type
     */
    public Type getType() {
        return type;
    }

    /**
     * Same as {@link Type#STARTED}.
     */
    public static Type STARTED = Type.STARTED;
    
    /**
     * Same as {@link Type#STOPPED}.
     */
    public static Type STOPPED = Type.STOPPED;
    
    /**
     * Same as {@link Type#EPOCH_STARTED}.
     */
    public static Type EPOCH_STARTED = Type.EPOCH_STARTED;    
    
    /**
     * Same as {@link Type#EPOCH_FINISHED}.
     */
    public static Type EPOCH_FINISHED = Type.EPOCH_FINISHED;
   
    /**
     * Same as {@link Type#MINI_BATCH}.
     */
    public static Type MINI_BATCH = Type.MINI_BATCH;
    
    /**
     * Same as {@link Type#ITERATION_FINISHED}.
     */
    public static Type ITERATION_FINISHED = Type.ITERATION_FINISHED;

}