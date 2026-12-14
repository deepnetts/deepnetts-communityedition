package deepnetts.tensor;


import deepnetts.net.layers.activation.ActivationFunction;
import deepnetts.util.DeepNettsException;
import deepnetts.util.RandomGenerator;
import java.io.Serializable;
import java.util.Arrays;
import java.util.function.Function;


/**
 * The base class for all tensors: it stores the values and implements the
 * operations that do not depend on rank. These methods treat the values as
 * one list of numbers, so they work the same way for a vector, a matrix or a
 * 4D tensor.
 *
 * <p>Unless its description says otherwise, an arithmetic method changes
 * this tensor rather than creating a new one, which avoids allocating memory
 * on every training step. Methods that return {@code this} can be chained:
 *
 * <pre>{@code
 * Tensor1D t = new Tensor1D(1f, 2f, 3f);
 * t.multiply(2).add(1);   // t is now [3, 5, 7]
 * }</pre>
 *
 * <p>Methods whose name ends in {@code Into}, and methods with a
 * {@code result} parameter, leave this tensor unchanged and write into
 * {@code result} instead.
 *
 * <p>Methods that combine two tensors work element by element, without
 * broadcasting: both tensors must have the same shape. A few methods throw an
 * exception if they don't; for the others, the result is unspecified.
 *
 * <p>This class is not thread-safe.
 *
 * @see Tensor
 * @see Tensors
 * @since 4.0.0
 */
public class TensorBase implements Tensor, Serializable {

    private static final long serialVersionUID = 9123299065043860349L;
 //   protected static final TensorVectorizationProvider vectorizationImpl;//= TensorVectorizationService.defaultProvider();

    /**
     * The shape of this tensor.
     *
     * @serial
     */
    protected Shape shape;

    /**
     * The number of dimensions of this tensor; equal to
     * {@code shape.numDimensions()}.
     *
     * @serial
     */
    protected int numDimensions;
    // Layout

    // NCHW layout depth == channels , fourth == batch, cols == width, rows = height
    // private final int[] shape = new int[4]; // dimensions
    /*
    0: N batch idx
    1: C channel/depth
    2: H rows
    3: W cols

    dodaj layout i metode koje u zavisnosti od layouta vracaju eleente iz shape niza
     */
    // dimensions = shape.length;
    // deep netts korsiti row-first order isto kao tf , to je c orderting
    // cuda kotristi col- first sto je fortran style
    //
    // u ndim indexu col je 0, row je 1, z je 2, fourth je 3 (to je stride)
    // good explanation and formulas for indexing
    // https://docs.scipy.org/doc/numpy/reference/arrays.ndarray.html
    /**
     * The values of this tensor, in the order described in the
     * {@linkplain deepnetts.tensor package description}. Subclasses must set
     * this array in their constructors, with a length equal to the product of
     * the dimensions in {@link #shape}.
     *
     * @serial
     */
    protected float values[]; // todo: use ByteBuffer instead of array in order to avoid range checking

    // remove and replace with costructor with shape param
//    protected TensorBase() {
//
//    }
    /**
     * Creates a tensor with the given shape and no values array. The
     * subclass constructor that calls this must then set {@link #values}.
     *
     * @param shape the shape of the tensor
     */
    protected TensorBase(Shape shape) {
        this.shape = shape;
        this.numDimensions = shape.numDimensions();
    }

    /**
     * Creates a tensor with the given shape that uses the given array for its
     * values. The array is not copied, so later changes to it change the
     * tensor.
     *
     * <p>The length of {@code values} must equal the product of all
     * dimensions in {@code shape}; otherwise the result is unspecified.
     *
     * @param shape the shape of the tensor
     * @param values the values of the tensor, in the order described in the
     *        {@linkplain deepnetts.tensor package description}
     */
    public TensorBase(Shape shape, final float... values) {
        // @layoutfix: ovo bi trebalo prilagoditi za NCHW layout
//        this.rows = shape.getDim(Shape.ROW_IDX);    // ovo bi bbio H odnosni 2 dimenzija
//        this.cols = shape.getDim(Shape.COL_IDX);     // ovo bi bio W odnosno 3 dimenzija
//        this.depth = shape.getDim(Shape.DEPTH_IDX);  // ovo bi bio C odnosno 1 dimenaizj
//        this.fourthDim = shape.getDim(3);            // ovo bi bio N - batch odnosno nulta dimenzija
        this.shape = shape;
        this.numDimensions = shape.numDimensions();
        this.values = values;
    }

    /**
     * Creates a deep copy of the given tensor. The new tensor has its own
     * copy of the shape and of the values, so changing one tensor does not
     * change the other.
     *
     * @param t the tensor to copy
     */
    protected TensorBase(TensorBase t) {
        this.shape = (Shape) t.shape.clone();
        this.numDimensions = t.numDimensions;
        this.values = new float[t.values.length];

        System.arraycopy(t.values, 0, values, 0, t.values.length);
    }

    /**
     * Returns a deep copy of this tensor.
     *
     * <p>Subclasses that do not override this method, such as
     * {@code Tensor3D} and {@code Tensor4D}, return a plain
     * {@code TensorBase} rather than an instance of their own class. To copy
     * a tensor and keep its class, use {@link #copy()}.
     *
     * @return a new tensor with the same shape and values
     */
    @Override
    public Object clone() {
        return new TensorBase(this);
    }

    // treba li  put metoda koja ce da ih vrati/upise nazad kad izracuna out? ili to ide u out tensor?
    // still under development dont use it!
    // pretpostavi d je dim
//    public final float getWithStride(final int[] idxs) {
//        // final int idx = idxs[3] * shape[2] * shape[1] * shape[0] + idxs[2] * shape[1] * shape[0] + idxs[1] * shape[0] + idxs[0];
//        // final int idx = fourth * rows * cols * depth             + z * rows * cols               + row * cols         + col;
//        final int idx = idxs[0] * shape[1] * shape[2] * shape[3] + idxs[1] * shape[2] * shape[3] + idxs[2] * shape[3] + idxs[3];
//        return values[idx];
//    }
    /**
     * {@inheritDoc}
     */
    @Override
    public final float[] getValues() {
        return values;
    }

    // ovu metodu vremenom izbaciti
    /**
     * Makes this tensor use the given array for its values. The array is not
     * copied: this tensor and the caller share it from now on. To copy values
     * into the existing array instead, use {@link #copyFrom(float[])}.
     *
     * @param values the new values, in the order described in the
     *        {@linkplain deepnetts.tensor package description}
     * @throws DeepNettsException if the length of {@code values} differs
     *         from {@link #numElements()}
     */
    public final void setValues(final float... values) {
        if (values.length != this.values.length) {
            throw new DeepNettsException("Arrays are not of same size!");
        }
        // uraditi ovde sa System.arrayCopy
        this.values = values;
    }

    /**
     * Copies the values of the given array into this tensor. Unlike
     * {@link #setValues(float...)}, this tensor keeps its own array, so later
     * changes to {@code src} do not affect it.
     *
     * @param src the values to copy, in the order described in the
     *        {@linkplain deepnetts.tensor package description}
     * @throws DeepNettsException if the length of {@code src} differs from
     *         {@link #numElements()}
     */
    public final void copyFrom(final float[] src) {
        if (src.length != this.values.length) {
            throw new DeepNettsException("Arrays are not of same size!");
        }
        System.arraycopy(src, 0, values, 0, values.length);
    }

    /**
     * Copies the values of the given tensor into this tensor.
     *
     * @param src the tensor to copy values from
     * @throws DeepNettsException if {@code src} does not have the same shape
     *         as this tensor
     */
    public final void copyFrom(final TensorBase src) {
        if (!shape.equals(src.shape)) throw new DeepNettsException("Tensor shapes do not match!");

        System.arraycopy(src.getValues(), 0, values, 0, values.length);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public final int numDimensions() {
        return numDimensions;
    }

    /**
     * Replaces the shape of this tensor. This does not change the values
     * array, so the new shape must have the same number of elements.
     *
     * @param shape the new shape
     */
    protected void setShape(Shape shape) {
        this.shape = shape;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Shape shape() {
        return shape;
    }

    /**
     * {@inheritDoc}
     */
    public final int numElements() {
        return values.length;
    }

    /**
     * Returns the shape and all values of this tensor as a string. Values are
     * listed in storage order, so the matrix {@code [[1, 2], [3, 4]]} gives
     * {@code "Shape:2,2 Values: [1.0,3.0,2.0,4.0]"}. The format is meant for
     * logging and may change.
     *
     * @return a string representation of this tensor
     */
    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();

        sb.append(this.shape.toString());
        sb.append(" Values: [");
        for (int i = 0; i < values.length; i++) {
            sb.append(values[i]);
            sb.append(",");
        }
        sb.deleteCharAt(sb.length() - 1);
        sb.append("]");
        return sb.toString();
    }

    /**
     * Returns the number of dimensions, the shape and all values of this
     * tensor as a string. Values are listed in storage order.
     *
     * @return a string representation of this tensor
     */
    public String toTsr() {
        StringBuilder sb = new StringBuilder();

        sb.append("dims:").append(numDimensions);
        sb.append("shape:").append(shape.toString());
        sb.append(" Values: [");
        for (int i = 0; i < values.length; i++) {
            sb.append(values[i]);
            sb.append(",");
        }
        sb.deleteCharAt(sb.length() - 1);
        sb.append("]");
        return sb.toString();
    }

    /**
     * Adds the given tensor to this tensor, element by element.
     *
     * <p>{@code t} must have the same shape as this tensor; otherwise the
     * result is unspecified.
     *
     * @param t the tensor to add
     * @return this tensor, to allow chaining
     */
    public final TensorBase add(final TensorBase t) {
        // if (!this.shape.equals(t.shape)) throw new IllegalArgumentException("Tensors are not of the same shape"); - what about broadcasting

        for (int i = 0; i < values.length; i++) {
            values[i] += t.values[i];
        }

        return this;
    }

    /**
     * Adds the given tensor to this tensor, element by element, and writes
     * the sum into {@code result}. This tensor and {@code t} are not changed.
     *
     * <p>{@code t} and {@code result} must have the same shape as this
     * tensor; otherwise the result is unspecified.
     *
     * @param t the tensor to add
     * @param result the tensor that receives the sum
     * @return this tensor, not {@code result}
     */
    public final TensorBase addInto(final TensorBase t, final TensorBase result) {
        // todo: check shape  - ne ubacuj nista dok ne budemo imali performance testove
        // if (!this.shape.equals(t.shape)) throw new IllegalArgumentException("Tensors are not of the same shape"); - what about broadcasting
        float[] resArr = result.getValues();

        for (int i = 0; i < values.length; i++) {
            resArr[i] = values[i] + t.values[i];
        }

        return this;
    }

    // not tested
    /**
     * Adds the given value to every element of this tensor.
     *
     * @param val the value to add
     * @return this tensor, to allow chaining
     */
    public final TensorBase add(final float val) {
        for (int i = 0; i < values.length; i++) {
            values[i] += val;
        }
        return this;
    }

    /**
     * Subtracts the given tensor from this tensor, element by element.
     *
     * @param t the tensor to subtract
     * @throws DeepNettsException if {@code t} does not have the same shape as
     *         this tensor
     */
    public final void sub(final TensorBase t) {
        // todo: check if dimensions match
        if (!this.shape.equals(t.shape)) {
            throw new DeepNettsException("Tensors are not equal shapes");
        }

        for (int i = 0; i < values.length; i++) {
            values[i] -= t.values[i];
        }
    }

    /**
     * Subtracts the given tensor from this tensor, element by element, and
     * writes the difference into {@code result}. This tensor and {@code t}
     * are not changed.
     *
     * <p>{@code t} and {@code result} must have the same shape as this
     * tensor; otherwise the result is unspecified.
     *
     * @param t the tensor to subtract
     * @param result the tensor that receives {@code this - t}
     * @return {@code result}
     */
    public final TensorBase sub(final TensorBase t, final TensorBase result) {
        // todo: check if dimensions match
        if (!this.shape.equals(t.shape)) {
//            throw new DeepNettsException("Tensors are not equal shapes");
        }

        float[] resArr = result.getValues();
        for (int i = 0; i < values.length; i++) {
            resArr[i] = values[i] - t.values[i];
        }
        return result;
    }

    /**
     * Subtracts the given value from every element of this tensor.
     *
     * @param val the value to subtract
     */
    public final void sub(final float val) {
        for (int i = 0; i < values.length; i++) {
            values[i] -= val;
        }
    }

    /**
     * Subtracts {@code t2} from {@code t1}, element by element, and stores
     * the difference in {@code t1}. Unlike {@code t1.sub(t2)}, this method
     * does not throw an exception if the shapes differ: {@code t2} must have
     * the same shape as {@code t1}, otherwise the result is unspecified.
     *
     * @param t1 the tensor to subtract from; receives the result
     * @param t2 the tensor to subtract
     */
    public final static void subInplace(final TensorBase t1, final TensorBase t2) {
        for (int i = 0; i < t1.values.length; i++) {
            t1.values[i] -= t2.values[i];
        }
    }

//    public final static float mse(final TensorBase t1, final TensorBase t2, final TensorBase result) {
//        for (int i = 0; i < t1.values.length; i++) {
//           result.values[i] = t1.values[i] - t2.values[i];
//           result.values[i] = result.values[i] * result.values[i];
//        }
//    }
    /**
     * Divides every element of this tensor by the given value.
     *
     * @param value the divisor
     */
    public final void div(final float value) {
        for (int i = 0; i < values.length; i++) {
            values[i] /= value;
        }
    }

    // element wise division
    /**
     * Divides each element of this tensor by the element at the same index
     * of the given array.
     *
     * @param divisors the divisors, in storage order; must have at least as
     *        many elements as this tensor
     */
    public final void div(final float[] divisors) {
        for (int i = 0; i < values.length; i++) {
            values[i] /= divisors[i];
        }
    }

    /**
     * Sets every element of this tensor to the given value.
     *
     * @param value the value to set
     */
    public final void fill(final float value) {
        for (int i = 0; i < values.length; i++) {
            values[i] = value;
        }
    }

    /**
     * Divides this tensor by the given tensor, element by element.
     *
     * <p>{@code t} must have the same shape as this tensor; otherwise the
     * result is unspecified.
     *
     * @param t the tensor of divisors
     */
    public final void div(TensorBase t) {
        // assumes both tensors are of the same shape
        for (int i = 0; i < values.length; i++) {
            this.values[i] = this.values[i] / t.values[i];
        }
    }

    // TODO: fix number of dimensions
    /**
     * Returns a deep copy of this tensor. Subclasses override this method to
     * return an instance of their own class.
     *
     * @return a new tensor with the same shape and values
     */
    public TensorBase copy() {
//        TensorBase newTensor = new TensorBase(rows, cols,  depth, fourthDim);
//        System.arraycopy(this.values, 0, newTensor.values, 0, this.values.length);
//        return newTensor;
        //throw new RuntimeException("Not implemented");
         return new TensorBase(this);
    }

    /**
     * Replaces every element of this tensor with the result of the given
     * function.
     *
     * <p>For activation functions, use {@link #apply(ActivationFunction)}.
     *
     * @implNote Each value is boxed to a {@code Float} and back, which is slow
     * for large tensors.
     *
     * @param f the function to apply to each element
     */
    public void apply(Function<Float, Float> f) {
        for (int i = 0; i < values.length; i++) {
            values[i] = f.apply(values[i]);
        }
    }

    /**
     * Applies the given activation function to every element of this tensor.
     *
     * @param af the activation function to apply
     * @return this tensor, to allow chaining
     * @see ActivationFunction#accept(Tensor)
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#activation-function">Activation function (glossary)</a>
     */
    public TensorBase apply(ActivationFunction af) {
        af.accept(this);
        return this;
    }

    /**
     * Compares this tensor with another object. They are equal if the other
     * object is of exactly the same class, and has the same shape and the
     * same values.
     *
     * <p>Values are compared exactly. To allow for rounding errors, use
     * {@link #equals(TensorBase, float)}.
     *
     * @param obj the object to compare with
     * @return {@code true} if {@code obj} is an equal tensor
     */
    @Override
    public boolean equals(Object obj) {
        if (this == obj) {
            return true;
        }
        if (obj == null) {
            return false;
        }
        if (getClass() != obj.getClass()) {
            return false;
        }
        final TensorBase other = (TensorBase) obj;
        if (!this.shape.equals(other.shape)) { // todo fix: implementiraj equals u shape do kraja
            return false;
        }
        if (this.numDimensions != other.numDimensions) {
            return false;
        }
        if (!Arrays.equals(this.values, other.values)) {
            return false;
        }
        return true;
    }

    /**
     * Returns a hash code computed from the shape and the values of this
     * tensor. Because tensors are mutable, the hash code changes when the
     * values change, so do not change a tensor while it is a key in a hash
     * map or an element of a hash set.
     *
     * @return a hash code for this tensor
     */
    @Override
    public int hashCode() {
        int hash = 3;
        hash = 41 * hash + this.shape.hashCode();
        hash = 41 * hash + this.numDimensions;
        hash = 41 * hash + Arrays.hashCode(this.values);
        return hash;
    }

    /**
     * Returns {@code true} if each element of this tensor differs from the
     * element at the same index in {@code t2} by at most {@code delta}. Use
     * this to compare results of floating-point calculations, which are
     * rarely exactly equal.
     *
     * <p>Shapes are not compared. Only the first {@link #numElements()}
     * elements of {@code t2} are checked, so {@code t2} must have at least
     * that many.
     *
     * @param t2 the tensor to compare with
     * @param delta the largest allowed difference between two elements
     * @return {@code true} if all compared elements are within {@code delta}
     */
    public boolean equals(TensorBase t2, float delta) {
        float[] arr2 = t2.getValues();

        for (int i = 0; i < values.length; i++) {
            if (Math.abs(values[i] - arr2[i]) > delta) {
                return false;
            }
        }
        return true;
    }

// todo: add clone using apache clone builder
    /**
     * Returns the {@linkplain #toString() string representations} of the
     * given tensors, joined with no separator.
     *
     * @param tensors the tensors to convert
     * @return the joined string representations
     */
    public static String valuesAsString(TensorBase[] tensors) {
        StringBuilder sb = new StringBuilder();

        for (TensorBase t : tensors) {
            sb.append(t.toString());
        }

        return sb.toString();
    }

    /**
     * Sets the values of this tensor from a string of comma-separated
     * numbers, in storage order. Whitespace around each number is ignored.
     *
     * <p>Only numbers that are followed by a comma are read, so the string
     * must end with a comma, for example {@code "1.0, 2.0, 3.0,"}. Elements
     * with no matching number keep their old values.
     *
     * @param values the comma-separated values
     * @throws ArrayIndexOutOfBoundsException if the string has more values
     *         than this tensor has elements
     * @throws NumberFormatException if a value is not a valid number
     */
    public void setValuesFromString(String values) {
        int startPos = 0, nextPos = 0;
        int idx = 0;
        while (nextPos != -1) {
            nextPos = values.indexOf(",", startPos);
            if (nextPos == -1) {
                continue;
            }
            String val = values.substring(startPos, nextPos);
            this.values[idx] = Float.parseFloat(val.trim());
            idx++;
            startPos = nextPos + 1;
        }
    }

    // layoutOrd je kako treba da bude u tenzoru, a u exportu je row major zbog citljivosti
    // uradi jos i transpose
    /**
     * Not supported by this class. {@link Tensor2D} and {@link Tensor4D}
     * override this method to read values given in row-major order; do not
     * call it on any other tensor.
     *
     * @param values comma-separated values in row-major order
     * @throws ClassCastException if this tensor is not a {@code Tensor2D} and
     *         {@code values} contains a comma
     */
    public void setValuesFromStringTransposed(String values) { // , int layoutOrd -> col, row ; nhw, nchw, nhwc
        // koji je layout u stringu a koji treba da bude u tenzoru
        // u stringu je layout row major
        // u tenzoru treba da je col major
        // po defaultu neka bude layoutOrd=0 row major, a layoutOrd=1 col major
        // problem je sto nije isti layout u tf exportu i u dn, mozda najbolje da resim export da bude kako treba
        int startPos = 0, nextPos = 0;
        int idx = 0, r = 0, c = 0;
        // rows and cols are available from attributes of this tensor
        // r and c are rows and columns from string
        while (nextPos != -1) {
            nextPos = values.indexOf(",", startPos);
            if (nextPos == -1) {
                continue; // potencijalni bug za psolednju vrednost, radi dobro jer ima zarez pre biases
            }
            String strVal = values.substring(startPos, nextPos);
            float val = Float.parseFloat(strVal.trim());

            ((Tensor2D) this).set(val, c, r); // ovde uradi transpose -@fix ovo obavezno promeni

            idx++;
            startPos = nextPos + 1;

            // rows and cols counter
            c++;
            throw new RuntimeException("This should never happen exception!");
//            if (c==rows) {// ovo nije dobro // ovo svakako prebaciti u 2d ili koji vec, vidi koji je rank pa po tome
//                c = 0;
//                r++;
//            }

        }
    }

    /**
     * Returns the sum of all elements of this tensor.
     *
     * @return the sum of all elements
     */
    public float sum() {
        float sum = 0;
        for (int i = 0; i < values.length; i++) {
            sum += values[i];
        }
        return sum;
    }

    /**
     * Returns the sum of the absolute values of all elements, which is the
     * L1 norm of this tensor.
     *
     * @apiNote L1 regularization adds this value to the loss.
     *
     * @return the L1 norm of this tensor
     */
    public float sumAbs() {
        float sum = 0;
        for (int i = 0; i < values.length; i++) {
            sum += Math.abs(values[i]);
        }
        return sum;
    }

    /**
     * Returns the sum of the squares of all elements. This is the
     * <em>square</em> of the L2 norm; the L2 norm itself is the square root
     * of this value.
     *
     * @apiNote Loss functions and L2 regularization use this sum.
     *
     * @return the sum of squared elements
     */
    public float sumSqr() {
        float sum = 0;
        for (int i = 0; i < values.length; i++) {
            sum += values[i] * values[i];
        }
        return sum;
    }

    /**
     * Sets every element of this tensor to a random value between 0.0
     * (inclusive) and 1.0 (exclusive), from a uniform distribution. Values
     * come from {@link RandomGenerator#getDefault()}, so setting its seed
     * makes the result repeatable.
     */
    public void randomize() {
        for (int i = 0; i < values.length; i++) {
            values[i] = RandomGenerator.getDefault().nextFloat();
        }
    }

    /**
     * Multiplies this tensor by the given tensor, element by element (also
     * called the Hadamard product). This is not matrix multiplication; for
     * that, see {@link Tensor2D#matMul(Tensor2D, Tensor2D)}.
     *
     * <p>{@code tensor2} must have the same shape as this tensor; otherwise
     * the result is unspecified.
     *
     * @param tensor2 the tensor to multiply by
     */
    public void multiplyElementWise(TensorBase tensor2) {
        for (int i = 0; i < values.length; i++) {
            values[i] *= tensor2.values[i];
        }
    }

    /**
     * Multiplies every element of this tensor by the given value.
     *
     * @param m the multiplier
     * @return this tensor, to allow chaining
     */
    public TensorBase multiply(float m) {
        for (int i = 0; i < values.length; i++) {
            values[i] *= m;
        }
        return this;
    }

    /**
     * Multiplies one element of this tensor by the given value.
     *
     * @param mul the multiplier
     * @param idx the index of the element in storage order
     * @throws ArrayIndexOutOfBoundsException if {@code idx} is negative or not
     *         less than {@link #numElements()}
     */
    public void multiply(float mul, int idx) {
        values[idx] *= mul;
    }

    /**
     * Replaces every element of this tensor with its square root. Negative
     * elements become {@code NaN}.
     *
     * @return this tensor, to allow chaining
     */
    public TensorBase sqrt() {
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) Math.sqrt(values[i]);
        }
        return this;
    }

    /**
     * Replaces every element of this tensor with its square.
     *
     * @return this tensor, to allow chaining
     */
    public TensorBase sqr() {
        for (int i = 0; i < values.length; i++) {
            values[i] = values[i] * values[i];
        }
        return this;
    }

    /**
     * Returns the mean (average) of all elements of this tensor.
     *
     * @return the mean of all elements
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#standardization">Standardization (glossary)</a>
     */
    public float mean() {
        float sum = 0;
        for (int i = 0; i < values.length; i++) {
            sum = sum + values[i];
        }
        return sum / (float) values.length;
    }

    /**
     * Returns the square root of the sum of squared differences between each
     * element and the given mean.
     *
     * <p>Note that this is <em>not</em> divided by the number of elements, so
     * it is larger than the standard deviation by a factor of
     * {@code sqrt(numElements())}. To get the population standard deviation,
     * divide the result by {@code (float) Math.sqrt(numElements())}.
     *
     * @param mean the mean of this tensor, usually from {@link #mean()}
     * @return the square root of the sum of squared deviations from
     *         {@code mean}
     */
    public float std(final float mean) {
        float sum = 0;
        for (int i = 0; i < values.length; i++) {
            sum += Math.pow(values[i] - mean, 2);
        }
        return (float) Math.sqrt(sum);
    }

    /**
     * Replaces every element that equals {@code toReplace} with
     * {@code replaceWith}. Elements are compared with {@code ==}, so this
     * cannot replace {@code NaN}.
     *
     * @param toReplace the value to look for
     * @param replaceWith the value to put in its place
     */
    public void replace(float toReplace, float replaceWith) {
        for (int i = 0; i < values.length; i++) {
            if (values[i] == toReplace) {
                values[i] = replaceWith;
            }
        }
    }

    /**
     * Returns {@code true} if any element of this tensor is {@code NaN}
     * (not a number).
     *
     * @apiNote During training, a {@code NaN} usually means the
     * <a href="https://www.deepnetts.com/cookbook/glossary/#learning-rate">learning
     * rate</a> is too high or the input data is not normalized.
     *
     * @return {@code true} if this tensor contains at least one {@code NaN}
     */
    public boolean containsNaN() {
        for(float v : this.values) {
            if (Float.isNaN(v)) return true;
        }

        return false;
    }

}
