package deepnetts.tensor;


import deepnetts.util.DeepNettsException;
import deepnetts.util.RandomGenerator;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

/**
 * Static methods that create tensors and work on tensors and plain
 * {@code float} arrays.
 *
 * <p>To create tensors, use {@link #zeros(int)}, {@link #ones(int)},
 * {@code random}, {@code create} or {@link #fromFile(String)}. For matrix
 * products without caches, use {@code dotProduct}.
 *
 * <p>Unless a method says otherwise, methods that take two arrays or tensors
 * require them to have the same length, and write their result into one of
 * the arguments rather than allocating a new one.
 *
 * @since 4.0.0
 */
public class Tensors {
    // todo: add statistic functions: var, std, min, max, range, mean, q1, q3, etc.

//    public static Tensor of(float[] arr, int[] shape) {
//        Tensor t =new Tensor(arr);
//        new Tensor
//        return t;
//    }
    
    /**
     * Returns a new array with the same values as the given one.
     *
     * @param arr the array to copy
     * @return a copy of {@code arr}
     */
    public static float[] copyOf(float[] arr) {
        float[] copy = new float[arr.length];
        System.arraycopy(arr, 0, copy, 0, arr.length);
        return copy;
    }

    // TODO: also set dimensions for dst
    /**
     * Copies the values of one tensor into another of the same shape.
     *
     * @param src the tensor to copy from
     * @param dest the tensor to copy into
     * @throws DeepNettsException if the tensors have different shapes
     */
    public static final void copy(final Tensor src, final Tensor dest) {
        // todo: check dimensions and shape
        if (src.shape().equals(dest.shape())) {
            System.arraycopy(src.getValues(), 0, dest.getValues(), 0, src.getValues().length);
        } else {
            throw new DeepNettsException("Tensor shapes do not match!");
        }
    }

    /**
     * Copies all values of one array into another.
     *
     * @param src the array to copy from
     * @param dest the array to copy into; must be at least as long as
     *        {@code src}
     * @throws IndexOutOfBoundsException if {@code dest} is shorter than
     *         {@code src}
     */
    public static final void copy(final float[] src, final float[] dest) {
        System.arraycopy(src, 0, dest, 0, src.length);
    }

    /**
     * Subtracts the given value from every element of the array, in place.
     *
     * @param arr the array to change
     * @param val the value to subtract
     */
    public static void sub(float[] arr, float val) {
        for(int i=0; i < arr.length; i++) {
            arr[i] = arr[i] - val;
        }
    }

    /**
     * Multiplies the first array by the second, element by element, and stores
     * the result in the first array.
     *
     * @param arr1 the array to change
     * @param arr2 the multipliers; must be at least as long as {@code arr1}
     */
    public static void multiply(float[] arr1, float[] arr2) {
        for (int i = 0; i < arr1.length; i++) {
            arr1[i] *= arr2[i];
        }
    }

    /**
     * Sets every element of one block of a 4D tensor, such as one convolutional
     * filter, to the given value.
     *
     * @param deltaWeights the tensor to change
     * @param fourthIdx the index of the block in the fourth dimension
     * @param val the value to set
     */
    public static void fillFourthDim(final Tensor4D deltaWeights, final int fourthIdx, final float val) {
        for (int row = 0; row < deltaWeights.rows(); row++) {
            for (int col = 0; col < deltaWeights.cols(); col++) {
                for (int z = 0; z < deltaWeights.depth(); z++) {
                    deltaWeights.set(val, fourthIdx, z, row, col);
                }
            }
        }
    }

    /**
     * Prevent instantiation of this class.
     */
    private Tensors() { }

    /**
     * Updates a running element-wise maximum of absolute values. For each index
     * {@code i}, if {@code |t[i]|} is greater than {@code max[i]}, then
     * {@code max[i]} is set to {@code |t[i]|}. Call this once per tensor to
     * find the largest absolute value seen at each position.
     *
     * <p>{@code max} should start with zeros or other non-negative values:
     * negative values are always replaced.
     *
     * @param t the tensor to compare
     * @param max the running maximum; updated in place, and must be a
     *        {@code TensorBase}
     * @return {@code max}
     * @throws ClassCastException if {@code max} is not a {@code TensorBase}
     */
    public static TensorBase absMax(final Tensor t, final Tensor max) {
        final float[] tValues= t.getValues();
        final float[] maxValues= max.getValues();

        for(int i=0; i < tValues.length; i++) {
            if (Math.abs(tValues[i]) > maxValues[i]) maxValues[i] = Math.abs(tValues[i]);
            }
        return (TensorBase)max;       
        }

    /**
     * Updates a running element-wise maximum of absolute values in arrays. Same
     * as {@link #absMax(Tensor, Tensor)}, but for arrays.
     *
     * @param arr the array to compare; must be at least as long as {@code max}
     * @param max the running maximum; updated in place
     * @return {@code max}
     */
    public static float[] absMax(final float[] arr, final float[] max) {
        for(int i=0; i < max.length; i++) {
            if (Math.abs(arr[i]) > max[i]) max[i] = Math.abs(arr[i]);
            }
        return max;
    }

    /**
     * Updates a running element-wise minimum of absolute values. For each index
     * {@code i}, if {@code |t[i]|} is less than {@code |min[i]|}, then
     * {@code min[i]} is set to {@code |t[i]|}.
     *
     * <p>Unlike {@code absMax}, this compares with the absolute value of
     * {@code min[i]}, and elements that are not replaced keep their sign.
     *
     * @param t the tensor to compare
     * @param min the running minimum; updated in place
     * @return {@code min}
     */
    public static TensorBase absMin(final TensorBase t, final TensorBase min) {
        final float[] tValues= t.getValues();
        final float[] minValues= min.getValues();

        for(int i=0; i < tValues.length; i++) {
            if (Math.abs(tValues[i]) < Math.abs(minValues[i])) minValues[i] = Math.abs(tValues[i]);
            }
        return min;
    }

    /**
     * Updates a running element-wise minimum of absolute values in arrays. Same
     * as {@link #absMin(TensorBase, TensorBase)}, but for arrays.
     *
     * @param arr the array to compare
     * @param min the running minimum; updated in place, and must be at least as
     *        long as {@code arr}
     * @return {@code min}
     */
    public static float[] absMin(final float[] arr, final float[] min) {
        for(int i=0; i < arr.length; i++) {
            if (Math.abs(arr[i]) < Math.abs(min[i])) min[i] = Math.abs(arr[i]);
            }
        return min;
    }

    /**
     * Divides every element of the array by the given value, in place.
     *
     * @param array the array to change
     * @param val the divisor
     */
    public static void div(final float[] array, final float val) {
        for (int i = 0; i < array.length; i++) {
            array[i] /= val;
        }
    }

    /**
     * Divides the first array by the second, element by element, and stores the
     * result in the first array.
     *
     * @param array the array to change
     * @param divisor the divisors; must be at least as long as {@code array}
     */
    public static void div(final float[] array, final float[] divisor) {
        for (int i = 0; i < array.length; i++) {
            array[i] = array[i] / divisor[i];
        }
    }

    
    /**
     * Multiplies a matrix by a column vector:
     * {@code resultC = matrixA * vectorB}. Element {@code r} of the result is
     * the dot product of row {@code r} of the matrix with the vector. Needs no
     * caches.
     *
     * <p>{@code vectorB} must have {@code matrixA.cols()} elements and
     * {@code resultC} must have {@code matrixA.rows()} elements; otherwise the
     * result is unspecified.
     *
     * @param matrixA the matrix
     * @param vectorB the vector
     * @param resultC the vector that receives the product
     * @return {@code resultC}
     */
    public static Tensor1D dotProduct(Tensor2D matrixA, Tensor1D vectorB, Tensor1D resultC) {

        //if (matrixA.cols() != vectorB.numElements()) throw new RuntimeException("Number of columns in matrix A must be same as number of vector elements");
        
        float prodSum;
        for (int rowA = 0; rowA < matrixA.rows(); rowA++) {
            prodSum = 0;
            for (int colA = 0; colA < matrixA.cols(); colA++) {
                prodSum += matrixA.get(rowA, colA) * vectorB.get(colA);
            }
            resultC.set(prodSum, rowA);
        }

        return resultC;
    }

    // todo:  implement using strassen algorithm - matrica mora biti stepen broja 2
    /**
     * Multiplies a matrix by a column vector, like
     * {@link #dotProduct(Tensor2D, Tensor1D, Tensor1D)}. The sizes must be as
     * described for {@code dotProduct}; otherwise the result is unspecified.
     *
     * @implNote Each row is copied into a temporary array first, which is
     * usually faster for large matrices.
     *
     * @param matrixA the matrix
     * @param vectorB the vector
     * @param resultC the vector that receives the product
     */
    public static void dotProductBuffered(Tensor2D matrixA, Tensor1D vectorB, Tensor1D resultC) {

        // if (matrixA.cols() != vectorB.numElements()) throw new DeepNettsException("Number of columns in matrix A must be same as number of vector elements");

        float prodSum;
        float[] rowBuff = new float[matrixA.cols()];
        float[] vectBuff = vectorB.getValues();
        float[] res = resultC.getValues();

        for (int rowA = 0; rowA < matrixA.rows(); rowA++) {
            rowBuff = matrixA.getRow(rowA, rowBuff);
            prodSum = 0;
            for (int colA = 0; colA < matrixA.cols(); colA++) {
                prodSum += rowBuff[colA] * vectBuff[colA];
            }
            res[rowA] = prodSum;
        }

    }

    
    // result = matrixA . matrixB
    // 
    /**
     * Multiplies two matrices: {@code result = matrixA * matrixB}. Reads the
     * current values directly, so unlike
     * {@link Tensor2D#matMul(Tensor2D, Tensor2D)} it needs no caches.
     *
     * <p>{@code result} must have {@code matrixA.rows()} rows and
     * {@code matrixB.cols()} columns; otherwise the result is unspecified.
     *
     * @param matrixA the left-hand matrix
     * @param matrixB the right-hand matrix
     * @param result the matrix that receives the product
     * @throws DeepNettsException if {@code matrixA.cols()} is not equal to
     *         {@code matrixB.rows()}
     */
    public static void dotProduct(Tensor2D matrixA, Tensor2D matrixB, Tensor2D result) {
        if (matrixA.cols() != matrixB.rows()) throw new DeepNettsException("Number of columns in matrix A does not match number of rows in matrix B! (They must be same)");

        for (int rowA = 0; rowA < matrixA.rows(); rowA++) {
            for (int colB = 0; colB < matrixB.cols(); colB++) {
                float prodSum = 0;
                for (int colA = 0; colA < matrixA.cols(); colA++) {
                    prodSum += matrixA.get(rowA, colA) * matrixB.get(colA, colB);
                }
                result.set(prodSum, rowA, colB);
            }
        }
    }

    /**
     * Computes the dot product of two vectors and stores it in element 0 of
     * {@code result}. Other elements of {@code result} are not changed.
     *
     * @param vectorA the first vector
     * @param vectorB the second vector
     * @param result the vector whose first element receives the dot product
     * @throws DeepNettsException if the vectors have different lengths
     */
    public static void dotProduct(Tensor1D vectorA, Tensor1D vectorB, Tensor1D result) {
        if (vectorA.numElements()!= vectorB.numElements()) throw new DeepNettsException("Number of elements in vevtor A does not match number of elements in vector B! (They must be same)");

        float prodSum = 0;
        for (int idx = 0; idx < vectorA.numElements(); idx++) {
            prodSum += vectorA.get(idx) * vectorB.get(idx);
        }
        result.set(prodSum, 0);
    }

    /**
     * Multiplies two matrices, like
     * {@link #dotProduct(Tensor2D, Tensor2D, Tensor2D)}.
     *
     * <p>{@code matrixA.cols()} must equal {@code matrixB.rows()}. Unlike
     * {@code dotProduct}, this method does not throw an exception if they
     * differ; the result is then unspecified.
     *
     * @implNote Rows and columns are copied into temporary arrays first.
     *
     * @param matrixA the left-hand matrix
     * @param matrixB the right-hand matrix
     * @param result the matrix that receives the product; must have
     *        {@code matrixA.rows()} rows and {@code matrixB.cols()} columns
     */
    public static void dotProductBuffered(Tensor2D matrixA, Tensor2D matrixB, Tensor2D result) {
        //  if (matrixA.cols() != matrixB.rows()) throw new DeepNettsException("Number of columns in matrix A must be same as number of rows in matrix B");
        // svaka matrica treba da ima rows and cols cache - i to i h kesiraj tako da mogu da primenim starusen algoritamz amnozenje
        // to ce biti idealno i za vector api
        // pored toga kao i block matric u strausenovom i uradi i multitjreaded
        float prodSum;
        float[] rowBuffA = new float[matrixA.cols()];
        float[] colBuffB = new float[matrixB.rows()];

        for (int rowA = 0; rowA < matrixA.rows(); rowA++) {
            rowBuffA = matrixA.getRow(rowA, rowBuffA); // kreiraj row cache umesto ovog                            
            for (int colB = 0; colB < matrixB.cols(); colB++) {
                colBuffB = matrixB.getCol(colB, colBuffB); // napravi i col cache - kreiraj cache pre bilo kakve operacije                
                prodSum = 0;
                for (int colA = 0; colA < matrixA.cols(); colA++) {
                    prodSum += rowBuffA[colA] * colBuffB[colA];
                }
                result.set(prodSum, rowA, colB);
            }
        }
    }

    
    
    
    /**
     * Subtracts the second array from the first, element by element, and stores
     * the result in the first array.
     *
     * @param array1 the array to change
     * @param array2 the array to subtract; must be at least as long as
     *        {@code array1}
     */
    public static final void sub(final float[] array1, final float[] array2) {
        for (int i = 0; i < array1.length; i++) {
            array1[i] -= array2[i];
        }
    }

    /**
     * Adds the second array to the first, element by element, and stores the
     * result in the first array.
     *
     * @param array1 the array to change
     * @param array2 the array to add; must be at least as long as
     *        {@code array1}
     */
    public static final void add(final float[] array1, final float[] array2) {
        for (int i = 0; i < array1.length; i++) {
            array1[i] += array2[i];
        }
    }

    // decimal scale
    
    // return min max mean std in one 
//    public static Tensor stats(Tensor t, Tensor min) {
//        final float[] tValues= t.getValues();
//        final float[] minValues= min.getValues();
//        
//        for(int i=0; i < tValues.length; i++) {
//            if (tValues[i] > minValues[i]) minValues[i] = tValues[i];
//        }
//        return min;       
//    }        
      
    /**
     * Returns a new vector of the given size with all elements set to 0.
     *
     * @param size the number of elements
     * @return a new vector of zeros
     * @throws IllegalArgumentException if {@code size} is less than 1
     */
    public static Tensor1D zeros(int size) {
        final Tensor1D t = new Tensor1D(size);
        t.fill(0);
        return t;
    }

    /**
     * Returns a new vector of the given size with all elements set to 1.
     *
     * @param size the number of elements
     * @return a new vector of ones
     * @throws IllegalArgumentException if {@code size} is less than 1
     */
    public static Tensor1D ones(int size) {
        final Tensor1D t = new Tensor1D(size);
        t.fill(1f);
        return t;
    }

    /**
     * Returns a new vector of the given size filled with random values between
     * 0.0 (inclusive) and 1.0 (exclusive), from a uniform distribution. Values
     * come from {@link RandomGenerator#getDefault()}, so setting its seed makes
     * the result repeatable.
     *
     * @param size the number of elements
     * @return a new vector of random values
     * @throws IllegalArgumentException if {@code size} is less than 1
     */
    public static Tensor1D random(final int size) {
        Tensor1D tensor = new Tensor1D(size);

        for (int i = 0; i < tensor.numElements(); i++) {
            tensor.set(RandomGenerator.getDefault().nextFloat(), i);
        }

        return tensor;
    }

    /**
     * Returns a new matrix of the given size filled with random values between
     * 0.0 (inclusive) and 1.0 (exclusive). See {@link #random(int)}.
     *
     * @param rows the number of rows
     * @param cols the number of columns
     * @return a new matrix of random values
     * @throws IllegalArgumentException if an argument is less than 1
     */
    public static Tensor2D random(int rows, int cols) {
        Tensor2D tensor = new Tensor2D(rows, cols);

        for (int r = 0; r < tensor.rows(); r++) {
            for (int c = 0; c < tensor.cols(); c++) {
                tensor.set(RandomGenerator.getDefault().nextFloat(), r, c);
            }
        }
        return tensor;
    }

    /**
     * Returns a new 3D tensor of the given size filled with random values
     * between 0.0 (inclusive) and 1.0 (exclusive). See {@link #random(int)}.
     *
     * @param depth the number of channels
     * @param rows the number of rows in each channel
     * @param cols the number of columns in each channel
     * @return a new tensor of random values
     * @throws IllegalArgumentException if an argument is less than 1
     */
    public static Tensor3D random(int depth, int rows, int cols) {
        Tensor3D tensor = new Tensor3D(depth, rows, cols);

        for (int z = 0; z < tensor.depth(); z++) {
            for (int r = 0; r < tensor.rows(); r++) {
                for (int c = 0; c < tensor.cols(); c++) {
                    tensor.set(RandomGenerator.getDefault().nextFloat(), z, r, c);
                }
            }
        }
        return tensor;
    }

    /**
     * Returns a new 4D tensor of the given size filled with random values
     * between 0.0 (inclusive) and 1.0 (exclusive). See {@link #random(int)}.
     *
     * @param fourthDim the size of the fourth (outermost) dimension
     * @param depth the number of channels in each block
     * @param rows the number of rows in each channel
     * @param cols the number of columns in each channel
     * @return a new tensor of random values
     * @throws IllegalArgumentException if an argument is less than 1
     */
    public static Tensor4D random(int fourthDim, int depth, int rows, int cols) {
        Tensor4D tensor = new Tensor4D(fourthDim, depth, rows, cols );

        // ma samo izvrti sve indekse u values i postavi random vrednosti
        for (int f = 0; f < tensor.fourthDim(); f++) {
            for (int z = 0; z < tensor.depth(); z++) {
                for (int r = 0; r < tensor.rows(); r++) {
                    for (int c = 0; c < tensor.cols(); c++) {
                        tensor.set(RandomGenerator.getDefault().nextFloat(), f, z, r, c);
                    }
                }
            }
        }
        return tensor;
    }

    /**
     * Writes the element-wise minimum of two tensors into {@code result}:
     * {@code result[i] = min(t1[i], t2[i])}. All three tensors must have the
     * same shape; otherwise the result is unspecified.
     *
     * @param t1 the first tensor
     * @param t2 the second tensor
     * @param result the tensor that receives the minimum; may be {@code t1} or
     *        {@code t2}
     */
    public static void min(Tensor t1, Tensor t2, Tensor result) {
        int size = t1.numElements();
        final float[] arr1 = t1.getValues();
        final float[] arr2 = t2.getValues();
        final float[] res = result.getValues();

        for(int i=0; i<size; i++) {
            res[i] = Math.min(arr1[i], arr2[i]);
        }

    }

    /**
     * Writes the element-wise maximum of two tensors into {@code result}:
     * {@code result[i] = max(t1[i], t2[i])}. All three tensors must have the
     * same shape; otherwise the result is unspecified.
     *
     * @param t1 the first tensor
     * @param t2 the second tensor
     * @param result the tensor that receives the maximum; may be {@code t1} or
     *        {@code t2}
     */
    public static void max(Tensor t1, Tensor t2, Tensor result) {
        int size = t1.numElements();

        final float[] arr1 = t1.getValues();
        final float[] arr2 = t2.getValues();
        final float[] res = result.getValues();

        for(int i=0; i<size; i++) {
            res[i] = Math.max(arr1[i], arr2[i]);
        }
    }

    /**
     * Returns a new matrix that uses the given array. Same as
     * {@link Tensor2D#Tensor2D(int, int, float[])}: the array is not copied and
     * must be in column-by-column order.
     *
     * @param rows the number of rows
     * @param cols the number of columns
     * @param values the elements, column by column
     * @return a new matrix
     * @throws IllegalArgumentException if a size is less than 1 or
     *         {@code values.length} is not {@code rows * cols}
     */
    public static Tensor2D create(int rows, int cols, float[] values) {
        return new Tensor2D(rows, cols, values);
    }

    /**
     * Returns a new 3D tensor that uses the given array. Same as
     * {@link Tensor3D#Tensor3D(int, int, int, float[])}.
     *
     * @param depth the number of channels
     * @param rows the number of rows in each channel
     * @param cols the number of columns in each channel
     * @param values the elements, in storage order
     * @return a new tensor
     * @throws IllegalArgumentException if a size is less than 1 or the number
     *         of values does not match
     */
    public static Tensor3D create(int depth, int rows, int cols, float[] values) {
        return new Tensor3D(depth, rows, cols,  values);
    }

    /**
     * Returns a new 4D tensor that uses the given array. Same as
     * {@link Tensor4D#Tensor4D(int, int, int, int, float[])}: the number of
     * values must be {@code fourthDim * depth * rows * cols}, otherwise the
     * result is unspecified.
     *
     * @param fourthDim the size of the fourth (outermost) dimension
     * @param depth the number of channels in each block
     * @param rows the number of rows in each channel
     * @param cols the number of columns in each channel
     * @param values the elements, in storage order
     * @return a new tensor
     * @throws IllegalArgumentException if a size is less than 1
     */
    public static Tensor4D create(int fourthDim, int depth, int rows, int cols, float[] values) {
        return new Tensor4D(fourthDim, depth, rows, cols, values);
    }

    /**
     * Reads a tensor of any rank from a text file written by one of the
     * {@code toFile} methods. The first line ({@code dims:N}) decides which
     * class is returned: {@link Tensor1D}, {@link Tensor2D}, {@link Tensor3D}
     * or {@link Tensor4D}.
     *
     * <pre>{@code
     * Tensor t = Tensors.fromFile("weights.txt");
     * if (t instanceof Tensor2D matrix) { ... }
     * }</pre>
     *
     * @param filePath the path of the file to read
     * @return a new tensor with the values from the file
     * @throws DeepNettsException if the number of dimensions is not 1 to 4
     * @throws IOException if the file cannot be read
     * @throws NumberFormatException if a value is not a valid number
     */
    public static Tensor fromFile(String filePath) throws IOException {
        Path path = Paths.get(filePath);
        List<String> lines = Files.readAllLines(path);

        String dimLine = lines.get(0);
        String dimStr = dimLine.substring(dimLine.lastIndexOf(":")+1);
        int dim = Integer.parseInt(dimStr);
        String shapeStr = lines.get(1);
        shapeStr = shapeStr.substring(shapeStr.lastIndexOf(":")+1);
        int[] shape = parseInts(shapeStr);

        // values: in line 2
        
        // u zavisnosti od broja dimenzija ucitavaj i vracaj 1d, 2d, 3d, 4d tenzore
        //todoL load shape and values
        if (dim == 1) {
            String valuesStr = lines.get(3);
            float[] values = parseFloats(valuesStr);
            Tensor1D tensor = new Tensor1D(values);
            return tensor;
        } else if (dim == 2) {
            final int rows = shape[0];
            final int cols = shape[1];
            Tensor2D tensor = new Tensor2D(rows, cols);
            int rowIdx = 0;
            for(int i=3; i< lines.size(); i++) {
                float[] rowVals = parseFloats(lines.get(i));
                tensor.setRow(rowIdx, rowVals);
                rowIdx++;
            }
            return tensor;
        } else if (dim == 3) {
            int depth = shape[0];
            int rows = shape[1];
            int cols = shape[2];
            Tensor3D tensor = new Tensor3D(depth, rows, cols);
            int rowIdx = 0, depthIdx=0;
            for(int i=3; i< lines.size(); i++) {
                float[] rowVals = parseFloats(lines.get(i));
                tensor.setRow(rowVals, depthIdx, rowIdx);
                rowIdx++;
                if (rowIdx == rows) {
                    rowIdx=0;
                    depthIdx++;
                }
            }
            return tensor;

        } else if (dim == 4) {
            int fourthDim = shape[0];
            int depth = shape[1];
            int rows = shape[2];
            int cols = shape[3];
            Tensor4D tensor = new Tensor4D(fourthDim, depth, rows, cols);
            int rowIdx = 0, depthIdx=0, fourthIdx=0;
            for(int i=3; i< lines.size(); i++) {
                float[] rowVals = parseFloats(lines.get(i));
                tensor.setRow(rowVals, fourthIdx, depthIdx, rowIdx);
                rowIdx++;
                if (rowIdx == rows) {
                    rowIdx=0;
                    depthIdx++;
                }

                if (depthIdx == depth) {
                    depthIdx = 0;
                    fourthIdx++;
                }
            }
            return tensor;
        }

        throw new DeepNettsException("Error reading tensor from file: "+filePath);

    }

    /**
     * Parses a string of comma-separated integers, such as {@code "3, 28, 28"}.
     * Whitespace around each number is ignored.
     *
     * @param str the string to parse
     * @return the parsed integers
     * @throws NumberFormatException if a part is not a valid integer
     */
    public static int[] parseInts(String str) {
        String[] parts = str.split(",");
        int[] values = new int[parts.length];
        for(int i =0; i<parts.length; i++) {
            values[i] = Integer.parseInt(parts[i].trim());
        }
        return values;
    }

    /**
     * Parses a string of comma-separated numbers, such as {@code "1.0, 2.5"}.
     * Whitespace around each number is ignored.
     *
     * @param str the string to parse
     * @return the parsed numbers
     * @throws NumberFormatException if a part is not a valid number
     */
    public static float[] parseFloats(String str) {
        String[] parts = str.split(",");
        float[] values = new float[parts.length];
        for(int i =0; i<parts.length; i++) {
            values[i] = Float.parseFloat(parts[i].trim());
        }
        return values;
    }

    }
