package deepnetts.data;

import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.TensorBase;

/**
 * One row of a data set: an input tensor and a target tensor.
 *
 * <pre>{@code
 * DataSetItem item = new DataSetItem(new float[] {0, 1}, new float[] {1});
 * }</pre>
 *
 * @since 4.0.0
 */
public class DataSetItem implements MLDataItem {

    private final TensorBase input; // network input
    private final TensorBase targetOutput; // target output for te corresponding input
    private float error; // error measure

   
    /**
     * Creates an item from two tensors. The tensors are stored, not copied.
     *
     * @param input the input
     * @param targetOutput the target output
     */
    public DataSetItem(TensorBase input, TensorBase targetOutput) {
        this.input = input;
        this.targetOutput = targetOutput;
    }

    /**
     * Creates an item from two arrays, wrapped in {@code Tensor1D} objects.
     *
     * @param in the input values; the array becomes the tensor's storage
     * @param targetOut the target values; the array becomes the tensor's
     *        storage
     */
    public DataSetItem(float[] in, float[] targetOut) {
        this.input = new Tensor1D(in);
        this.targetOutput = new Tensor1D(targetOut);
    }

    @Override
    public TensorBase getInput() {
        return input;
    }

    @Override
    public TensorBase getTargetOutput() {
        return targetOutput;
    }

    @Override
    public float getError() {
        return error;
    }

    @Override
    public void setError(float error) {
        this.error = error;
    }

    @Override
    public String toString() {
        return "DataSetItem{" + "input=" + input + ", targetOutput=" + targetOutput + ", error=" + error + '}';
    }

}
