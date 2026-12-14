package deepnetts.tensor;

/**
 * A multidimensional array of {@code float} values, also called a tensor.
 * This interface gives the {@linkplain #shape() shape}, the
 * {@linkplain #numDimensions() number of dimensions}, the
 * {@linkplain #numElements() number of elements} and the
 * {@linkplain #getValues() values} of a tensor of any rank.
 *
 * <p>Methods that work on all values at once, such as activation functions,
 * accept a {@code Tensor}. To read or write one element by its position, use
 * {@link Tensor1D}, {@link Tensor2D}, {@link Tensor3D} or {@link Tensor4D}.
 *
 * @see TensorBase
 * @see Shape
 * @since 4.0.0
 */
public interface Tensor {

    /**
     * Returns the number of dimensions of this tensor, also called its rank.
     * For example, a vector has one dimension and a matrix has two.
     *
     * @return the number of dimensions, from 1 to 4
     */
    public int numDimensions();

    /**
     * Returns the total number of elements in this tensor. This is the
     * product of all dimensions in its {@linkplain #shape() shape}, and the
     * length of the array returned by {@link #getValues()}.
     *
     * @return the number of elements in this tensor
     */
    public int numElements();

    /**
     * Returns the shape of this tensor, which gives the size of each
     * dimension.
     *
     * @return the shape of this tensor
     */
    public Shape shape();

    /**
     * Returns the array that holds the values of this tensor. The array is
     * not a copy: changes made to it change the tensor, and changes made to
     * the tensor are visible in the array. The order of elements is
     * described in the {@linkplain deepnetts.tensor package description}.
     *
     * @return the values of this tensor, not a copy
     */
    public float[] getValues();

    //TBD
    // public Layout getLayout(); row major, col major, nchw ...
}
