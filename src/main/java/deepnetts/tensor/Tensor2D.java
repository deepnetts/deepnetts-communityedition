package deepnetts.tensor;

import deepnetts.core.DeepNetts;
import static deepnetts.tensor.Tensors.parseFloats;
import static deepnetts.tensor.Tensors.parseInts;
import deepnetts.util.DeepNettsException;
import deepnetts.util.DeepNettsThreadPool;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.stream.IntStream;


/**
 * A two-dimensional tensor: a matrix of {@code float} values with a fixed
 * number of rows and columns.
 *
 * <p>Fully connected layers store their weights in a {@code Tensor2D}, one
 * row per neuron. In batch training, outputs and errors are also
 * {@code Tensor2D}s, with one column per sample.
 *
 * <p>Values are stored column by column: element {@code (row, col)} is at
 * index {@code col * rows() + row} of {@link #getValues()}.
 *
 * <pre>{@code
 * Tensor2D m = new Tensor2D(new float[][] {{1, 2},
 *                                           {3, 4}});
 * m.get(0, 1);     // 2
 * m.getValues();   // [1, 3, 2, 4]
 * }</pre>
 *
 * <h2>Matrix multiplication</h2>
 *
 * <p>For speed, {@link #matMul(Tensor2D, Tensor2D)} reads cached copies of
 * the rows of this matrix and the columns of the other one. Create them
 * with {@link #createRowsCache()} and {@link #createColsCache()}, and again
 * after the values change: the caches are not updated automatically. For a
 * product without caches, use
 * {@link Tensors#dotProduct(Tensor2D, Tensor2D, Tensor2D)}.
 *
 * @see Tensors#random(int, int)
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#weight">Weight (glossary)</a>
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#batch">Batch (glossary)</a>
 * @since 4.0.0
 */
public final class Tensor2D extends TensorBase {

    /**
     * The number of rows and columns.
     *
     * @serial
     */
    private final int rows, cols;
    /**
     * Copies of the rows and columns used by {@code matMul}; {@code null} until
     * created. Note: these are not transient, so they are saved along with the
     * values when this tensor is serialized.
     *
     * @serial
     */
    private float[][] rowsCache, colsCache;
    
    /**
     * The thread pool used by {@code matMulMT}; {@code null} until set. Note:
     * this field is not transient, and the pool is not serializable.
     *
     * @serial
     */
    private DeepNettsThreadPool threadPool;

    // private final Layout layout = Layout.NCHW;
    /**
     * Creates a matrix with the given number of rows and columns, with all
     * elements set to zero.
     *
     * @param rows the number of rows
     * @param cols the number of columns
     * @throws IllegalArgumentException if {@code rows} or {@code cols} is less
     *         than 1
     */
    public Tensor2D(int rows, int cols) {
        super(Shape.of(rows, cols));
        if (rows <= 0) {
            throw new IllegalArgumentException("Number of rows cannot be negative or zero: " + rows);
        }
        if (cols <= 0) {
            throw new IllegalArgumentException("Number of columns cannot be negative or zero: " + cols);
        }

        this.rows = rows;
        this.cols = cols;
        values = new float[rows * cols];
    }

    /**
     * Creates a matrix that uses the given array for its values. The array is
     * not copied, so later changes to it change this tensor.
     *
     * <p>The values must be in column-by-column order, as described in the
     * {@linkplain Tensor2D class description}: the first {@code rows} values
     * are the first column. To create a matrix from rows, use
     * {@link #Tensor2D(float[][])}.
     *
     * @param rows the number of rows
     * @param cols the number of columns
     * @param values the elements, column by column
     * @throws IllegalArgumentException if {@code rows} or {@code cols} is less
     *         than 1, or if {@code values.length} is not {@code rows * cols}
     */
    public Tensor2D(int rows, int cols, float[] values) {
        super(Shape.of(rows, cols));
        if (rows <= 0) {
            throw new IllegalArgumentException("Number of rows cannot be zero or negative: " + rows);
        }
        if (cols <= 0) {
            throw new IllegalArgumentException("Number of cols cannot be zero or negative: " + cols);
        }
        if (rows * cols != values.length) {
            throw new IllegalArgumentException("Number of values does not match tensor dimensions! " + values.length);
        }

        this.rows = rows;
        this.cols = cols;
        this.values = values; // @layoutfix: ovde bi values morao da bude u column first formatu - to zavisi od toga sta mu se prosledi
    }

    /**
     * Creates a matrix from a two-dimensional array, where {@code vals[r][c]}
     * is the element in row {@code r} and column {@code c}. The values are
     * copied.
     *
     * <p>{@code vals} must not be empty, and all rows must have the same
     * length; otherwise the result is unspecified.
     *
     * @param vals the elements, as an array of rows
     */
    public Tensor2D(final float[][] vals) {
        super(Shape.of(vals.length, vals[0].length));
        this.rows = vals.length;
        this.cols = vals[0].length;
        this.values = new float[rows * cols];

        // copy array values into tensor
        for (int row = 0; row < rows; row++) {
            for (int col = 0; col < cols; col++) {
                set(vals[row][col], row, col);
            }
        }
    }

    /**
     * Returns the number of columns in this matrix.
     *
     * @return the number of columns
     */
    public final int cols() {
        return cols;
    }

    /**
     * Returns the number of rows in this matrix.
     *
     * @return the number of rows
     */
    public final int rows() {
        return rows;
    }

    /**
     * Returns the element at the given row and column.
     *
     * <p>{@code row} must be from 0 to {@code rows() - 1} and {@code col} from
     * 0 to {@code cols() - 1}; otherwise the result is unspecified. In
     * particular, an index that is too large may return an element from
     * another row or column instead of throwing an exception.
     *
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     * @return the element at {@code (row, col)}
     */
    public final float get(final int row, final int col) {
        final int idx = col * rows + row;
        return values[idx];
    }

    /**
     * Sets the element at the given row and column. Note that the value comes
     * first.
     *
     * <p>The indexes must be in range, as for {@link #get(int, int)};
     * otherwise the result is unspecified.
     *
     * @param val the new value
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     */
    public final void set(final float val, final int row, final int col) {
        final int idx = col * rows + row;
        values[idx] = val;
    }

    /**
     * Sets all elements of one row.
     *
     * @param rowIdx the index of the row, starting at 0
     * @param rowData the new values of the row, one per column
     * @throws ArrayIndexOutOfBoundsException if {@code rowIdx} is negative
     * @throws RuntimeException if {@code rowData.length} is not
     *         {@link #cols()}, or if {@code rowIdx} is not less than
     *         {@link #rows()}
     */
    public void setRow(final int rowIdx, final float[] rowData) {
        if (rowData.length != cols) {
            throw new RuntimeException("Row length does not match the number of tensor columns:" + rowData.length);
        }
        if (rowIdx >= rows) {
            throw new RuntimeException("Row index is greater then the  number of tensor rows:" + rowIdx);
        }

        for (int colIdx = 0; colIdx < rowData.length; colIdx++) {
            set(rowData[colIdx], rowIdx, colIdx);
        }
    }

    /**
     * Sets all elements of one column.
     *
     * @param colIdx the index of the column, starting at 0
     * @param colData the new values of the column, one per row
     * @throws ArrayIndexOutOfBoundsException if {@code colIdx} is negative
     * @throws RuntimeException if {@code colData.length} is not
     *         {@link #rows()}, or if {@code colIdx} is not less than
     *         {@link #cols()}
     */
    public void setCol(final int colIdx, final float[] colData) {
        if (colData.length != rows) {
            throw new RuntimeException("Col length does not match the number of tensor rows:" + colData.length);
        }
        if (colIdx >= cols) {
            throw new RuntimeException("Col index is greater then the  number of tensor rows:" + colIdx);
        }

        for (int rowIdx = 0; rowIdx < colData.length; rowIdx++) {
            set(colData[rowIdx], rowIdx, colIdx);
        }

    }

    /**
     * Creates or refreshes the cached copy of each row of this matrix. Call
     * this before using this matrix as the left operand of {@code matMul}, and
     * again after its values change.
     *
     * @see #getRowsCache(int)
     */
    public void createRowsCache() {
        rowsCache = new float[rows][cols];
        for (int rowIdx = 0; rowIdx < rows; rowIdx++) {
            float[] row = new float[cols];
            rowsCache[rowIdx] = getRow(rowIdx, row);
        }
    }

    /**
     * Creates or refreshes the cached copy of each column of this matrix. Call
     * this before using this matrix as the right operand of
     * {@link #matMul(Tensor2D, Tensor2D)}, and again after its values change.
     *
     * @see #getColsCache(int)
     */
    public void createColsCache() {
        colsCache = new float[cols][rows];
        for (int c = 0; c < cols; c++) {
            float[] col = new float[rows];
            colsCache[c] = getCol(c, col);
        }
    }

    /**
     * Creates or refreshes both the rows cache and the columns cache.
     *
     * @see #createRowsCache()
     * @see #createColsCache()
     */
    public void createRowsAndColsCache() {
        createRowsCache();
        createColsCache();
    }
    
    /**
     * Copies one row of this matrix into the given array. This reads the
     * current values, not the rows cache.
     *
     * @param rowIdx the index of the row, starting at 0
     * @param rowBuff the array to copy into; must have at least {@link #cols()}
     *        elements
     * @return {@code rowBuff}
     */
    public float[] getRow(final int rowIdx, final float[] rowBuff) {
        // vrati vektor sa svim vrednostima u redu row, po svim kolonama c
        for (int idx = rowIdx, c = 0; c < cols; c++, idx += rows) { // idx < (row+1)*cols
            rowBuff[c] = values[idx];
        }

        return rowBuff;
    }

    /**
     * Copies one column of this matrix into the given array. This reads the
     * current values, not the columns cache.
     *
     * @param col the index of the column, starting at 0
     * @param colBuff the array to copy into; must have at least {@link #rows()}
     *        elements
     * @return {@code colBuff}
     * @throws IndexOutOfBoundsException if {@code col} is out of range or
     *         {@code colBuff} is too short
     */
    public float[] getCol(final int col, final float[] colBuff) {

        /*for(int idx=col*rows, r=0; r<rows; r++, idx++) {
            colBuff[r] = values[idx];
        }*/
        System.arraycopy(this.values, col * rows, colBuff, 0, rows);

        return colBuff;
    }

    /**
     * Adds the given value to the element at the given row and column.
     *
     * @param value the value to add
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     */
    public final void add(final float value, final int row, final int col) {
        final int idx = col * rows + row;
        values[idx] += value;
    }

    // todo : createTest
    /**
     * Adds a vector to every column or to every row of this matrix.
     *
     * <ul>
     *   <li>If the vector has {@link #rows()} elements, element {@code i} is
     *       added to every element of row {@code i}, so the vector is added
     *       to each column.
     *   <li>Otherwise, if it has {@link #cols()} elements, element {@code j}
     *       is added to every element of column {@code j}, so the vector is
     *       added to each row.
     * </ul>
     *
     * <p>For a square matrix the first rule always applies.
     *
     * @apiNote A layer uses this method to add its biases to the outputs of a
     * whole batch, which has one column per sample.
     *
     * @param toAdd the vector to add
     * @return this tensor, to allow chaining
     * @throws DeepNettsException if the vector's length is neither
     *         {@code rows()} nor {@code cols()}
     */
    public final Tensor2D add(final Tensor1D toAdd) { // by row ot by col, param?

        if (this.rows != toAdd.numElements() && this.cols != toAdd.numElements()) {
            throw new DeepNettsException("Lenghts don't match => 2D shape:" + this.shape + "Vector lenght: " + toAdd.numElements());
        }

        if (DeepNetts.getInstance().useVectorAPI()) {
     //       vectorizationImpl.addVectorized(this, toAdd);
            return this;
        }

        // add to cols
        if (this.rows == toAdd.numElements()) {
            for (int c = 0; c < cols; c++) {
                final int colOffset = c * rows;
                for (int i = 0; i < toAdd.numElements(); i++) {
                    this.values[colOffset + i] += toAdd.values[i];
                }
            }
        } else if (this.cols == toAdd.numElements()) { // add to rows
            for (int r = 0; r < rows; r++) {
                for (int i = 0; i < toAdd.numElements(); i++) {
                    this.values[r + i * rows] += toAdd.values[i]; //??? check ali mislim da je dobro
                }
            }
        } else {
            throw new DeepNettsException("Bad tensor size :" + toAdd.numElements());
        }

        return this;
    }

    /**
     * Subtracts the given value from the element at the given row and column.
     *
     * @param val the value to subtract
     * @param row the row index, starting at 0
     * @param col the column index, starting at 0
     */
    public final void sub(final float val, final int row, final int col) {
        final int idx = col * rows + row;
        values[idx] -= val;
    }

    /**
     * Returns a deep copy of this matrix. The rows and columns caches are not
     * copied.
     *
     * @return a new {@code Tensor2D} with the same size and values
     */
    @Override
    public TensorBase copy() {
        Tensor2D newTensor = new Tensor2D(rows, cols);
        System.arraycopy(this.values, 0, newTensor.values, 0, this.values.length);
        return newTensor;
    }

    /**
     * Returns a deep copy of this matrix. Same as {@link #copy()}.
     *
     * @return a new {@code Tensor2D} with the same size and values
     */
    @Override
    public Object clone() {
        Tensor2D newTensor = new Tensor2D(rows, cols);
        System.arraycopy(this.values, 0, newTensor.values, 0, this.values.length);
        return newTensor;
    }

    // todo: create method transpose into
    /**
     * Returns a new matrix that is the transpose of this one: element
     * {@code (r, c)} of this matrix is element {@code (c, r)} of the result.
     * This matrix is not changed.
     *
     * @return a new matrix with {@link #cols()} rows and {@link #rows()}
     *         columns
     * @see #transposeInto(Tensor2D)
     */
    public Tensor2D getTransposed() {
        Tensor2D transposed = new Tensor2D(cols, rows);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                float v = get(r, c);
                transposed.set(v, c, r);
            }
        }
        return transposed;
    }
    
    /**
     * Writes the transpose of this matrix into the given matrix, without
     * allocating a new one. This matrix is not changed.
     *
     * <p>{@code transposed} must have {@link #cols()} rows and
     * {@link #rows()} columns; otherwise the result is unspecified.
     *
     * @param transposed the matrix that receives the transpose
     * @return {@code transposed}
     */
    public Tensor2D transposeInto(Tensor2D transposed) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                final float v = get(r, c);
                transposed.set(v, c, r);
            }
        }
        return transposed;
    }
    

    /**
     * Sets the values of this matrix from comma-separated numbers that describe
     * its <em>transpose</em> row by row. This is the layout TensorFlow uses for
     * dense-layer weights, which have one row per input rather than one row per
     * neuron. For a matrix with 2 rows and 3 columns, the string
     * {@code "1,2,3,4,5,6,"} gives
     *
     * <pre>
     * 1 3 5
     * 2 4 6
     * </pre>
     *
     * <p>Every number, including the last one, must be followed by a comma, and
     * the string must contain at least {@code rows() * cols()} numbers. Extra
     * numbers are ignored.
     *
     * <p><strong>Warning:</strong> if the last number is not followed by a
     * comma, or there are too few numbers, this method never returns.
     *
     * @param values comma-separated values of the transposed matrix, row by row
     * @throws NumberFormatException if a value is not a valid number
     * @see <a href="https://www.deepnetts.com/cookbook/examples/image-classification/tensorflow-vggnet16-import/">Importing TensorFlow weights (example)</a>
     */
    @Override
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
        while (idx < rows * cols) {
            nextPos = values.indexOf(",", startPos);
            if (nextPos == -1) {
                continue; // potencijalni bug za psolednju vrednost, radi dobro jer ima zarez pre biases
            }
            String strVal = values.substring(startPos, nextPos);
            float val = Float.parseFloat(strVal.trim());

            if (c == rows) { // jer je transponovano
                c = 0;
                r++;
            }

            this.set(val, c, r);

            startPos = nextPos + 1;
            idx++;
            // rows and cols counter
            c++;

        }
    }

    /**
     * Reads a matrix from a text file written by {@link #toFile(String)}.
     * The file lists one row per line:
     *
     * <pre>
     * dims:2
     * shape:2,3
     * values:
     * 1.0,2.0,3.0
     * 4.0,5.0,6.0
     * </pre>
     *
     * @param filePath the path of the file to read
     * @return a new matrix with the values from the file
     * @throws DeepNettsException if the file does not describe a 2D tensor
     * @throws IOException if the file cannot be read
     * @throws NumberFormatException if a value is not a valid number
     * @see Tensors#fromFile(String)
     */
    public static Tensor2D fromFile(String filePath) throws IOException {
        Path path = Paths.get(filePath);
        List<String> lines = Files.readAllLines(path);

        String dimLine = lines.get(0);
        String dimStr = dimLine.substring(dimLine.lastIndexOf(":") + 1);
        int dim = Integer.parseInt(dimStr);
        String shapeStr = lines.get(1);
        shapeStr = shapeStr.substring(shapeStr.lastIndexOf(":") + 1);
        int[] shape = parseInts(shapeStr);

        if (dim == 2) {
            final int rows = shape[0];
            final int cols = shape[1];
            Tensor2D tensor = new Tensor2D(rows, cols);
            int rowIdx = 0;
            for (int i = 3; i < lines.size(); i++) {
                float[] row = parseFloats(lines.get(i));
                tensor.setRow(rowIdx, row);
                rowIdx++;
            }
            return tensor;
        }

        throw new DeepNettsException("Error reading 2D tensor from file: " + filePath);
    }

    /**
     * Writes this matrix to a text file, one row per line, in the format read
     * by {@link #fromFile(String)}. An existing file is overwritten.
     *
     * <p>Unlike {@code toFile} in the other tensor classes, this method does
     * not throw an {@code IOException}. If writing fails, the error is logged
     * and the method returns normally.
     *
     * @param filePath the path of the file to write
     */
    public void toFile(String filePath) {

        StringBuilder sb = new StringBuilder();

        sb.append("dims:2").append("\n");
        sb.append("shape:").append(rows).append(",").append(cols).append("\n");
        sb.append("values:\n");

        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                sb.append(get(i, j));
                if (j < cols - 1) {
                    sb.append(",");
                }
            }
            sb.append("\n");
        }

        Path path = Paths.get(filePath);
        try {
            Files.write(path, sb.toString().getBytes());
        } catch (IOException ex) {
            Logger.getLogger(Tensor2D.class.getName()).log(Level.SEVERE, null, ex);
        }
    }
    
    /**
     * Writes the sum of each column of this matrix into the given vector:
     * element {@code c} of the vector becomes the sum of column {@code c}.
     *
     * <p>Despite its name, this method does <em>not</em> square the values
     * before adding them.
     *
     * @param sumSqr the vector that receives the sums; must have at least
     *        {@link #cols()} elements
     * @return {@code sumSqr}
     */
    public Tensor1D sqrSumByCol(Tensor1D sumSqr) {

        for (int c = 0; c < cols; c++) {
            float sum = 0f;
            for(int r=0; r< rows; r++) {
                sum += get(r, c);
            }
            sumSqr.set(sum, c);
        }
        
        return sumSqr;
    }    

    // todo: eliminisi pojedinacno setovanje vrednosti u rezultatu, nego napravi rowCache koji ces da system.arraycopy
    // da radi sa rows cachom u rezultatu
    // uses rowcache so it expects rows cache to be created before invocation
    /**
     * Multiplies this matrix by {@code matrixB} and writes the product into
     * {@code result}. This matrix and {@code matrixB} are not changed.
     *
     * <p>Call {@link #createRowsCache()} on this matrix and
     * {@link #createColsCache()} on {@code matrixB} first, and again after
     * their values change: the product is computed from the caches.
     *
     * <p>If this matrix has a {@linkplain #setThreadPool thread pool}, the
     * product is computed with several threads, as in
     * {@link #matMulMT(Tensor2D, Tensor2D)}. If
     * {@link deepnetts.core.DeepNetts#getMaxThreads()} is greater than 1, the
     * thread pool is required.
     *
     * <p>{@code result} must have {@link #rows()} rows and
     * {@code matrixB.cols()} columns; otherwise the result is unspecified.
     *
     * @param matrixB the right-hand matrix
     * @param result the matrix that receives the product
     * @return {@code result}
     * @throws DeepNettsException if {@code this.cols()} is not equal to
     *         {@code matrixB.rows()}
     * @throws NullPointerException if a required cache or thread pool has not
     *         been created
     */
    public Tensor2D matMul(Tensor2D matrixB, Tensor2D result) {

        if (this.cols != matrixB.rows) {
            throw new DeepNettsException("Dimensions don't match: A.cols = " + this.cols + " B.rows = " + matrixB.rows);
        }

        if (DeepNetts.getInstance().useVectorAPI()) {
          //  matMulVectorized(matrixB, result);
            return result;
        }
        
        if (DeepNetts.getInstance().getMaxThreads()>1 || threadPool != null) {
            matMulMT(matrixB, result);
            return result;
        }        

        //final float[][] resultRowsCache = result.rowsCache;
        for (int rowA = 0; rowA < this.rows; rowA++) {
            final float[] row = rowsCache[rowA];
            for (int colB = 0; colB < matrixB.cols(); colB++) {
                final float[] col = matrixB.colsCache[colB];
                //  final float[] resRowCache = result.rowsCache[rowA];
                float prodSum = 0;
                for (int colA = 0; colA < cols(); colA++) {
                    prodSum += row[colA] * col[colA]; // prvo samo izmnozi a onda saberi sve elemente to moze da se vektorizuje
                    // prodSum += matrixA.get(rowA, colA) * matrixB.get(colA, colB);
                }
                //   resRowCache[colB] = prodSum;
                result.set(prodSum, rowA, colB); // ovo zameni sa result row cache i setuj row u resultu
            }
            //result.setRow(resRowCache, rowA); rowCAche setuj i
            // update values from rows cache
        }
        return result;
    }

    // uses rowcache so it expects rows cache to be created before invocation    
    /**
     * Multiplies this matrix by a column vector and writes the product into
     * {@code result}: element {@code r} of the result is the dot product of row
     * {@code r} of this matrix with {@code vectorB}.
     *
     * <p>The rows are read from the rows cache, so call
     * {@link #createRowsCache()} first, and again after this matrix changes.
     *
     * <p>{@code vectorB} must have {@link #cols()} elements and
     * {@code result} must have {@link #rows()} elements; otherwise the result
     * is unspecified.
     *
     * @apiNote A fully connected layer uses this method to compute its outputs
     * from its inputs, with its weights as this matrix.
     *
     * @param vectorB the vector to multiply by
     * @param result the vector that receives the product
     * @return {@code result}
     * @throws NullPointerException if the rows cache has not been created
     */
    public Tensor1D matMul(Tensor1D vectorB, Tensor1D result) {

        if (DeepNetts.getInstance().useVectorAPI()) {
         //   matMulVectorized(vectorB, result);
            return result;
        }

        //final float[][] resultRowsCache = result.rowsCache;
        final float[] productCache = new float[cols]; // use this instead prodSum below in order to enforce auto
        for (int rowA = 0; rowA < this.rows; rowA++) {
            final float[] row = rowsCache[rowA];
            final float[] vect = vectorB.values;
            //  final float[] resRowCache = result.rowsCache[rowA];
            float prodSum = 0;
            for (int colA = 0; colA < cols(); colA++) {
                prodSum += row[colA] * vect[colA]; // refactor this so it can be autovectorized
                // prodSum += matrixA.get(rowA, colA) * matrixB.get(colA, colB);
            }
            //   resRowCache[colB] = prodSum;
            result.set(prodSum, rowA); // ovo zameni sa result row cache i setuj row u resultu

            //result.setRow(resRowCache, rowA); rowCAche setuj i
            // update values from rows cache
        }
        return result;
    }

    /**
     * Returns the cached copy of one row, as created by
     * {@link #createRowsCache()}. The returned array is the cache itself, not a
     * copy; it does not reflect changes made to this matrix after the cache was
     * created.
     *
     * @param rowIdx the index of the row, starting at 0
     * @return the cached row
     * @throws NullPointerException if the rows cache has not been created
     */
    public float[] getRowsCache(int rowIdx) {
        return rowsCache[rowIdx];
    }

    /**
     * Returns the cached copy of one column, as created by
     * {@link #createColsCache()}. The returned array is the cache itself, not a
     * copy; it does not reflect changes made to this matrix after the cache was
     * created.
     *
     * @param colIdx the index of the column, starting at 0
     * @return the cached column
     * @throws NullPointerException if the columns cache has not been created
     */
    public float[] getColsCache(int colIdx) {
        return colsCache[colIdx];
    }



    /**
     * Adds the product of this matrix and the transpose of {@code inputs} to
     * {@code result}: {@code result += this * inputs}<sup>T</sup>.
     *
     * <p>Existing values in {@code result} are kept and added to.
     * {@code inputs} must have as many columns as this matrix, and
     * {@code result} must have {@link #rows()} rows and {@code inputs.rows()}
     * columns; otherwise the result is unspecified.
     *
     * @apiNote During batch training, this matrix holds the errors of a layer
     * (one row per neuron, one column per sample) and {@code inputs} holds its
     * inputs (one row per input, one column per sample). The result is then
     * the sum of the weight
     * <a href="https://www.deepnetts.com/cookbook/glossary/#gradient">gradients</a>
     * over the whole batch.
     *
     * @param inputs the right-hand matrix, before transposing
     * @param result the matrix the product is added to
     */
    public void outerProductAccumulate(Tensor2D inputs, Tensor2D result) {

        int D = rows();          // deltas
        int I = inputs.rows();   // inputs
        int B = inputs.cols();   // batch size

        for (int b = 0; b < B; b++) {
            for (int d = 0; d < D; d++) {
                float deltaVal = get(d, b);
                for (int i = 0; i < I; i++) {
                    float inputVal = inputs.get(i, b);
                    result.add(deltaVal * inputVal, d, i);
                }
            }
        }

    }

    /**
     * Multiplies this matrix by {@code matrixB} using several threads, and
     * writes the product into {@code result}. The rows of this matrix are split
     * among the threads. The method returns when all threads have finished.
     *
     * <p>Requires the same caches as {@link #matMul(Tensor2D, Tensor2D)}, and a
     * thread pool set with {@link #setThreadPool(DeepNettsThreadPool)}. The
     * sizes must match as for {@code matMul}; unlike {@code matMul}, this
     * method does not throw an exception if they don't, and the result is then
     * unspecified.
     *
     * @param matrixB the right-hand matrix
     * @param result the matrix that receives the product
     * @return {@code result}
     * @throws NullPointerException if the thread pool or a required cache has
     *         not been set
     * @throws RuntimeException if the calling thread is interrupted while
     *         waiting
     */
    public Tensor2D matMulMT(Tensor2D matrixB, Tensor2D result) {
        List<Callable<Tensor2D>> dotProductTasksMatrixMatrix = createMTTasks(matrixB, result);
        try {
            threadPool.getExecutorService().invokeAll(dotProductTasksMatrixMatrix);
            return result;
        } catch (InterruptedException ex) {
            throw new RuntimeException("mat Mul threading exception", ex);
        }
    }
    
    

    /**
     * Sets the thread pool used by {@link #matMulMT(Tensor2D, Tensor2D)}. After
     * this call, {@link #matMul(Tensor2D, Tensor2D)} uses it too.
     *
     * @param threadPool the thread pool to use, or {@code null} for none
     */
    public void setThreadPool(DeepNettsThreadPool threadPool) {
        this.threadPool = threadPool;
    }

    private List<Callable<Tensor2D>> createMTTasks(Tensor2D matrixB, Tensor2D result) {
           int numThreads = DeepNettsThreadPool.getMaxThreadsNum(); 
           int rowsPerThread, numTasks;
           int minRowColsPerThread = 128;// 16x8, 16x16
           
           if (rows < numThreads)  { // single thread
               rowsPerThread = rows;               
               numTasks = 1;
           }
/*           if (cols*matrixB.rows < minRowColsPerThread)  {
           
           }*/
           else {
               rowsPerThread = rows / numThreads; // dodaj i slucaj da je rowsPerThread manje od thresholda
               numTasks = numThreads;                                             
           }
           // dodaj i granu da ima min redova / operacija, min broredova*broj kolona po threadu npr 32, ili min operaciaj po threadu a to je prozivod rows*cols
            //int rowsPerThread = ( rows > numThreads ? rows / numThreads : 1);
           
           List<Callable<Tensor2D>> dotProductTasksMatrixMatrix = new ArrayList<>();
           for(int t = 0; t< numTasks; t++) {
               // ako ima ostatak poslednji to mora da ihvati - najbolje i prvi ili da se raspodeli
               int startRow = rowsPerThread*t;
               int endRow = rowsPerThread*(t+1);
               if ( (rows % numTasks !=0) && (rows - endRow)<numThreads) {
                   endRow += rows - endRow; //bolje bi bilo raspodeli ti ih ravnomerno na prethodne, ali za sada radi ovako
               }
               MatrixMatrixDotProductCallable task = new MatrixMatrixDotProductCallable(matrixB, result, startRow, endRow);
               dotProductTasksMatrixMatrix.add(task);
           }            
            
            return dotProductTasksMatrixMatrix;
    }

    /**
     * Writes the sum of each row of this matrix into the given vector: element
     * {@code r} of the vector becomes the sum of all columns in row {@code r}.
     *
     * <p>Note that the result has one element per <em>row</em>, not per
     * column.
     *
     * @apiNote When the columns are the samples of a batch, this adds up each
     * neuron's values over the batch, for example to compute bias gradients.
     *
     * @param sumTensor the vector that receives the sums; must have at least
     *        {@link #rows()} elements
     * @return {@code sumTensor}
     */
    public Tensor1D sumByColInto(Tensor1D sumTensor) {
        // batch dim are cols
       for(int r=0; r < rows; r++) {
            float sum = 0f;           
            for (int c = 0; c < cols; c++) {
                sum += get(r, c);
            }
            sumTensor.set(sum, r);
        }
        
        return sumTensor;
    }

    
    
    
    private class MatrixMatrixDotProductCallable implements Callable<Tensor2D> {

        Tensor2D a, b, result;
        int startRow, endRow;

        // a je this u ovom slucaju
        public MatrixMatrixDotProductCallable(Tensor2D b, Tensor2D result, int startRow, int endRow) {
            this.a = Tensor2D.this;
            this.b = b;
            this.result = result;
            this.startRow = startRow;
            this.endRow = endRow;
        }


        @Override
        public Tensor2D call() throws Exception {
            for (int rowAidx = startRow; rowAidx < endRow; rowAidx++) {
                final float[] rowA = a.getRowsCache(rowAidx); //
                for (int colBidx = 0; colBidx < b.cols(); colBidx++) {
                    final float[] colB = b.getColsCache(colBidx);
                    float prodSum = 0;
                    for (int colAidx = 0; colAidx < a.cols(); colAidx++) {
                        prodSum += rowA[colAidx] * colB[colAidx];
                        // prodSum[colAidx] = rowA[colAidx] * colB[colAidx];  // ovde ce moci auto vektorizacija  a ispod ih sve saberi                       
                    }
//                    for (int i = 0; i < prodSum.length; i++) {
//                        prodSum += prodSum[i];
//                    }
                    result.set(prodSum, rowAidx, colBidx); // nemoj pojedinacno da setujes nego celu kolonu ,ali ispod ove for petlje
                }
            }
            return result;
        }

    }    

}
