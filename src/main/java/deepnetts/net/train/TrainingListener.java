package deepnetts.net.train;
import java.util.EventListener;

/**
 * Receives events while a network trains, such as the end of each epoch.
 * Use it to print progress, plot the loss, or call
 * {@link BackpropagationTrainer#stop()}.
 *
 * <pre>{@code
 * trainer.addListener(event -> {
 *     if (event.getType() == TrainingEvent.Type.EPOCH_FINISHED) {
 *         System.out.println(event.getSource().getTrainingLoss());
 *     }
 * });
 * }</pre>
 *
 * @apiNote The trainer calls listeners on the training thread, so keep
 * them fast: an {@code ITERATION_FINISHED} listener runs once per sample.
 *
 * @see BackpropagationTrainer#addListener(TrainingListener)
 * @since 4.0.0
 */
public interface TrainingListener extends EventListener {
    
    /**
     * Called for every training event.
     *
     * @param event the event
     */
    public void handleEvent(TrainingEvent event);
}
