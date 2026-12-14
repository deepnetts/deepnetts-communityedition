package deepnetts.tensor;

import java.io.Serializable;
import java.util.Arrays;

/**
 * The size of each dimension of a tensor. A shape with dimensions
 * {@code (3, 28, 28)}, for example, describes a tensor with 3 channels of
 * 28 rows and 28 columns each.
 *
 * <p>A shape has at most four dimensions, and every dimension is at least 1.
 * Dimensions are listed from the outermost to the innermost, in the same
 * order as the constructor arguments of the matching tensor class:
 * {@code (rows, cols)} for {@link Tensor2D},
 * {@code (depth, rows, cols)} for {@link Tensor3D} and
 * {@code (fourthDim, depth, rows, cols)} for {@link Tensor4D}.
 *
 * <p>Two shapes are equal if they have the same dimensions in the same order.
 *
 * <p>Shapes are intended to be immutable, but see {@link #getDimensions()}.
 *
 * @see Tensor#shape()
 * @see <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#check-the-dimensions">Check the dimensions (developer guide)</a>
 * @since 4.0.0
 */
public final class Shape implements Serializable {
    /**
     * The largest number of dimensions a shape can have.
     *
     * @serial
     */
    private final int MAX_DIMENSIONS = 4;

    /**
     * The size of each dimension, from the outermost to the innermost.
     *
     * @serial
     */
    private final int[] dimensions;

    /**
     * The number of dimensions; equal to {@code dimensions.length}.
     *
     * @serial
     */
    private final int numDimensions; // rank

    /**
     * Creates a shape with the given dimensions. The array is copied, so
     * changing it later does not change this shape.
     *
     * @param dimensions the size of each dimension, from the outermost to the
     *        innermost
     * @throws IllegalArgumentException if {@code dimensions} is {@code null},
     *         has more than four elements, or contains a value less than 1
     */
    public Shape(int... dimensions) {
        if (dimensions == null) throw new IllegalArgumentException("Shape dimensions cannot be null!");
        if (dimensions.length > MAX_DIMENSIONS) throw new IllegalArgumentException("Tensor shape can have max "+MAX_DIMENSIONS+" dimesions: "+dimensions.length);

        int[] newDim = new int[dimensions.length];
        for(int i=0; i<newDim.length; i++) {
            if(i<dimensions.length) {
                if (dimensions[i]<1) throw new IllegalArgumentException("Shape dimension must be greater than zero!");
                newDim[i] = dimensions[i];
            }
        }
        this.dimensions = newDim;
        this.numDimensions = dimensions.length;
    }

    /**
     * Returns the size of each dimension, from the outermost to the innermost.
     *
     * <p>The returned array is the one this shape uses internally, not a
     * copy. Do not modify it: doing so changes this shape and every tensor
     * that uses it.
     *
     * @return the dimensions of this shape
     */
    public int[] getDimensions() {
        return dimensions;
    }

    /**
     * Returns the size of one dimension.
     *
     * @param dimIdx the position of the dimension, where 0 is the outermost
     * @return the size of the dimension at {@code dimIdx}
     * @throws ArrayIndexOutOfBoundsException if {@code dimIdx} is negative or
     *         not less than {@link #numDimensions()}
     */
    public int getDim(final int dimIdx){
        return dimensions[dimIdx];
    }

    /**
     * Returns the number of dimensions in this shape, also called its rank.
     *
     * @return the number of dimensions
     */
    public int numDimensions() {
        return numDimensions;
    }

    /**
     * Returns a string with the dimensions of this shape, for example
     * {@code "Shape:3,28,28"}. The format is meant for logging and may change.
     *
     * @return a string representation of this shape
     */
    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        sb.append("Shape:");
        for(int d : dimensions) {
            sb.append(d).append(",");
        }
        sb.deleteCharAt(sb.length()-1);
        return sb.toString();
    }

    @Override
    public int hashCode() {
        int hash = 7;
        hash = 97 * hash + Arrays.hashCode(this.dimensions);
        hash = 97 * hash + this.numDimensions;
        return hash;
    }

    /**
     * Compares this shape with another object. They are equal if the other
     * object is also a {@code Shape} with the same dimensions in the same
     * order.
     *
     * @param obj the object to compare with
     * @return {@code true} if {@code obj} is an equal shape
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
        final Shape other = (Shape) obj;
        if (this.numDimensions != other.numDimensions) {
            return false;
        }
        return Arrays.equals(this.dimensions, other.dimensions);
    }

    /**
     * Returns a shape with the given dimensions. This is a shorter way to
     * write {@code new Shape(dimensions)}.
     *
     * <pre>{@code
     * Shape imageShape = Shape.of(3, 28, 28); // 3 channels of 28 x 28
     * }</pre>
     *
     * @param dimensions the size of each dimension, from the outermost to the
     *        innermost
     * @return a new shape
     * @throws IllegalArgumentException if {@code dimensions} is {@code null},
     *         has more than four elements, or contains a value less than 1
     */
    public static Shape of(int... dimensions) {
        return new Shape(dimensions);
    }

    /**
     * Returns a new shape with the same dimensions as this one.
     *
     * @return a copy of this shape
     */
    @Override
    public Object clone() {
        Shape cloned = new Shape(this.dimensions);
        return cloned;
    }




    // @layoutfix: NCHW ? Interfejs layout koji sadrzi samo konstante? NCHW i NHWC
    // umesto atribut koristi elemente niza ali to ce jos da uspori na cpu
    /**
     * Position of the row dimension in a {@link Tensor2D} shape.
     * Do not use this with 3D or 4D shapes, where rows are at a different
     * position.
     */
    public static final int ROW_IDX=0;

    /**
     * Position of the column dimension in a {@link Tensor2D} shape.
     * Do not use this with 3D or 4D shapes, where columns are at a different
     * position.
     */
    public static final int COL_IDX=1;

    /**
     * Position 2 of a shape. Despite its name, this is <em>not</em> where the
     * tensor classes put the depth dimension: {@link Tensor3D} puts depth at
     * position 0 and {@link Tensor4D} at position 1. To get the depth of a
     * tensor, use {@link Tensor3D#depth()} or {@link Tensor4D#depth()}.
     */
    public static final int DEPTH_IDX=2;  // ovaj bi trebalo d abude prvi


    // ovo imam u cudnn TensorLayout
    // interna privatna klasa
    // Layout  NCHW  HNWC  i unutra ove konstante
    // ili Layout nchw i hnwc
    // Layout ima atribute h n w c i onda instance
    /* ovo static final bi bio NCHW
    public static final int N_IDX=0;
    public static final int CH_IDX=1;  // ovaj bi trebalo d abude prvi
    public static final int ROW_IDX=2;
    public static final int COL_IDX=3;

    a NHWC
    public static final int N_IDX=0;
    public static final int ROW_IDX=1;
    public static final int COL_IDX=2;
    public static final int CH_IDX=3;  // ovaj bi trebalo d abude prvi


   */

}
