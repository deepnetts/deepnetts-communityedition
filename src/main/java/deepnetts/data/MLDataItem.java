package deepnetts.data;

import deepnetts.tensor.TensorBase;

/**
 * One example for training or testing a model: an input and the target
 * output the model should give for it.
 *
 * <p>Implement this interface to train on your own objects; most code
 * uses {@link DataSetItem} or {@link ExampleImage}.
 *
 * @since 4.0.0
 */
public interface MLDataItem { // <I, O>

    /**
     * Returns the input of this example.
     *
     * @return the input tensor (not a copy)
     */
    public TensorBase getInput();
    
    /**
     * Returns the output the model should give for the input.
     *
     * @return the target tensor (not a copy)
     */
    public TensorBase getTargetOutput();
    
    /**
     * Returns the error value stored with this example.
     *
     * @return the stored error, 0 if none was set
     * @apiNote Nothing in Deep Netts sets this value during training; it
     *          holds whatever {@link #setError(float)} last stored.
     */
    public float getError(); //  ja bih zapravo trebalo da uzmem vrednost koja je dodata na ukupni loss za ovaj patern to je jedna vrednost a ane ceo niz
    /**
     * Stores an error value with this example.
     *
     * @param error the value to store
     */
    public void setError(float error);
}
