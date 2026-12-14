package deepnetts.tensor;

import deepnetts.core.DeepNetts;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import static deepnetts.tensor.Tensors.parseInts;
import deepnetts.util.DeepNettsException;
import java.io.IOException;

/**
 * A one-dimensional tensor: a vector of {@code float} values.
 *
 * <p>Fully connected layers use a {@code Tensor1D} for their outputs, errors
 * (deltas) and biases when they process one sample at a time.
 *
 * <pre>{@code
 * Tensor1D v = new Tensor1D(1f, 2f, 3f);
 * v.set(10f, 0);         // v is now [10, 2, 3]
 * float x = v.get(1);    // 2
 * }</pre>
 *
 * <p>Note that {@link #set(float, int)} and {@link #add(float, int)} take the
 * value first and the index second.
 *
 * <p>Be careful with single whole numbers: {@code new Tensor1D(5)} calls
 * {@link #Tensor1D(int)} and creates a vector of five zeros, while
 * {@code new Tensor1D(5f)} creates a vector holding the single value 5.
 *
 * @see Tensors#zeros(int)
 * @see Tensors#random(int)
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#bias">Bias (glossary)</a>
 * @since 4.0.0
 */
public class Tensor1D extends TensorBase {

    /**
     * Creates a vector of the given size, with all elements set to zero.
     * Note that an {@code int} argument always selects this constructor; to
     * create a one-element vector holding a value, pass a {@code float}, as in
     * {@code new Tensor1D(5f)}.
     *
     * @param size the number of elements
     * @throws IllegalArgumentException if {@code size} is less than 1
     */
    public Tensor1D(int size) {
        super(Shape.of(size));

        if (size <= 0) {
            throw new IllegalArgumentException("Size of tensor cannot be negative or zero: " + size);
        }

        this.setShape(Shape.of(size));
        this.numDimensions = 1;
        this.values = new float[size];
    }

    /**
     * Creates a vector that holds the given values. The array is not copied, so
     * later changes to it change this tensor.
     *
     * @param values the elements of the vector
     * @throws IllegalArgumentException if {@code values} is empty
     */
    public Tensor1D(final float... values) {
        super(Shape.of(values.length));
        this.numDimensions = 1;
        this.values = values;
    }

    // ovaj konstruktor potencijalno izbaciti - sta ce mu shape za 1f enzor? zameni ga sa Tenzor4D tamo gde s e koristi u tf importu
    /**
     * Creates a vector with the given shape that uses the given array for its
     * values. The array is not copied.
     *
     * <p>Neither the rank of {@code shape} nor the length of {@code values} is
     * checked; the shape should have one dimension equal to
     * {@code values.length}. Prefer {@link #Tensor1D(float...)}.
     *
     * @param shape the shape of the tensor
     * @param values the elements of the vector
     */
    public Tensor1D(Shape shape, float[] values) {
        super(shape, values);
        this.numDimensions = 1;
    }

    /**
     * Returns the element at the given index.
     *
     * @param idx the index of the element, starting at 0
     * @return the element at {@code idx}
     * @throws ArrayIndexOutOfBoundsException if {@code idx} is negative or not
     *         less than {@link #numElements()}
     */
    public final float get(final int idx) {
        return values[idx];
    }

    /**
     * Sets the element at the given index.
     *
     * @param val the new value
     * @param idx the index of the element, starting at 0
     * @throws ArrayIndexOutOfBoundsException if {@code idx} is negative or not
     *         less than {@link #numElements()}
     */
    public final void set(final float val, final int idx) {
        values[idx] = val;
    }

    /**
     * Adds the given value to the element at the given index.
     *
     * @param value the value to add
     * @param idx the index of the element, starting at 0
     * @throws ArrayIndexOutOfBoundsException if {@code idx} is negative or not
     *         less than {@link #numElements()}
     */
    public final void add(final float value, final int idx) {
        values[idx] += value;
    }

    /**
     * Adds the given vector to this vector, element by element.
     *
     * <p>Unlike {@link TensorBase#add(TensorBase)}, this method checks that
     * both vectors have the same length. Which of the two runs depends on the
     * declared type of the argument: a {@code Tensor1D} passed through a
     * variable of type {@code TensorBase} uses the unchecked version.
     *
     * @param toAdd the vector to add
     * @return this tensor, to allow chaining
     * @throws DeepNettsException if the vectors have different lengths
     */
    public final Tensor1D add(final Tensor1D toAdd) { // by row ot by col, param?

        if (values.length != toAdd.values.length) {
            throw new DeepNettsException("Lengths don't match: " + values.length + "!=" + toAdd.values.length);
        }
        if (DeepNetts.getInstance().useVectorAPI()) {
    //        vectorizationImpl.addVectorized(this, toAdd);
            return this;
        }

        for (int i = 0; i < this.numElements(); i++) {
            values[i] += toAdd.values[i];
        }

        return this;
    }


    /**
     * Returns a deep copy of this vector.
     *
     * @return a new {@code Tensor1D} with the same values
     */
    @Override
    public TensorBase copy() {
        Tensor1D newTensor = new Tensor1D(this.values.length);
        System.arraycopy(this.values, 0, newTensor.values, 0, this.values.length);
        return newTensor;
    }

    /**
     * Returns a deep copy of this vector. Same as {@link #copy()}.
     *
     * @return a new {@code Tensor1D} with the same values
     */
    @Override
    public Object clone() {
        Tensor1D newTensor = new Tensor1D(this.values.length);
        System.arraycopy(this.values, 0, newTensor.values, 0, this.values.length);
        return newTensor;
    }

    /**
     * Returns a vector that holds the given values. Same as
     * {@code new Tensor1D(values)}; the array is not copied.
     *
     * @param values the elements of the vector
     * @return a new vector that uses {@code values}
     * @throws IllegalArgumentException if {@code values} is empty
     */
    public static Tensor1D of(float[] values) {
        return new Tensor1D(values);
    }

    /**
     * Reads a vector from a text file written by {@link #toFile(String)}.
     * The file has this format:
     *
     * <pre>
     * dims:1
     * shape:3
     * values:
     * 1.0,2.0,3.0
     * </pre>
     *
     * <p>The {@code shape} line must match the number of values; otherwise the
     * result is unspecified.
     *
     * @param filePath the path of the file to read
     * @return a new vector with the values from the file
     * @throws DeepNettsException if the file does not describe a 1D tensor
     * @throws IOException if the file cannot be read
     * @throws NumberFormatException if a value is not a valid number
     * @see Tensors#fromFile(String)
     */
    public static Tensor1D fromFile(String filePath) throws IOException {
        Path path = Paths.get(filePath);
        List<String> lines = Files.readAllLines(path);

        // Prva linija: dimenzija
        String dimLine = lines.get(0);
        String dimStr = dimLine.substring(dimLine.lastIndexOf(":") + 1).trim();
        int dim = Integer.parseInt(dimStr);

        // Druga linija: shape
        String shapeLine = lines.get(1);
        String shapeStr = shapeLine.substring(shapeLine.lastIndexOf(":") + 1).trim();
        int[] shape = parseInts(shapeStr); // npr: [10] za shape:10

        if (dim == 1) {
            // Telo tenzora pocinje od trece linije
            String valuesLine = lines.get(3).trim(); // preskace liniju "values:"
            String[] parts = valuesLine.split(",");
            float[] values = new float[parts.length];

            for (int i = 0; i < parts.length; i++) {
                values[i] = Float.parseFloat(parts[i].trim());
            }

            return Tensor1D.of(values);
        }

        throw new DeepNettsException("Error reading 1D tensor from file: " + filePath);
    }

    /**
     * Writes this vector to a text file, in the format read by
     * {@link #fromFile(String)}. An existing file is overwritten.
     *
     * @param filePath the path of the file to write
     * @throws IOException if the file cannot be written
     */
    public void toFile(String filePath) throws IOException {
        int length = values.length;

        StringBuilder sb = new StringBuilder();
        sb.append("dims:1\n");
        sb.append("shape:").append(length).append("\n");
        sb.append("values:\n");

        // Svi elementi u jednom redu, odvojeni zarezima
        for (int i = 0; i < length; i++) {
            sb.append(get(i));
            if (i < length - 1) {
                sb.append(",");
            }
        }
        sb.append("\n");

        Path path = Paths.get(filePath);
        Files.write(path, sb.toString().getBytes());
    }

    /**
     * Computes the outer product of this vector and another vector, and writes
     * it into {@code result}. Element {@code (i, j)} of the result is
     * {@code this[i] * otherTensor[j]}. Existing values in {@code result} are
     * overwritten.
     *
     * <p>{@code result} must have {@code numElements()} rows and
     * {@code otherTensor.numElements()} columns; otherwise the result is
     * unspecified.
     *
     * @param otherTensor the second vector
     * @param result the matrix that receives the outer product
     */
    public void outerProduct(Tensor1D otherTensor, Tensor2D result) {
        
        if (DeepNetts.getInstance().useVectorAPI()) {
          //  vectorizationImpl.outerProductVectorized(this, otherTensor, result);
            return;
        }
        
        float valA, valB;
        int idx;
        int rowsA = this.numElements();
        int colsB = otherTensor.numElements();

        for (int i = 0; i < rowsA; i++) {
            valA = values[i];

            for (int j = 0; j < colsB; j++) {
                valB = otherTensor.values[j];

                // COLUMN-MAJOR: idx = col * rows + row
                idx = j * rowsA + i;
                result.values[idx] = valA * valB;
            }
        }
    }
}
