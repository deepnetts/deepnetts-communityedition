package deepnetts.util;

import java.util.Arrays;

/**
 * The format of a CSV file: delimiter, header, column names and column
 * types. Made by {@link deepnetts.data.DataSets#detectCsvFormat}.
 *
 * @since 4.0.0
 */
public class CsvFormat {
    private String delimiter;
    private boolean hasHeader;
    private String[] columnNames;
    private ColumnType[] columnTypes;
    private int numColumns;
    
    /**
     * Returns the column delimiter.
     *
     * @return the delimiter, or {@code null} if not set
     */
    public String getDelimiter() {
        return delimiter;
    }

    /**
     * Sets the column delimiter.
     *
     * @param delimiter the column delimiter
     */
    public void setDelimiter(String delimiter) {
        this.delimiter = delimiter;
    }

    /**
     * Returns whether the first line holds the column names.
     *
     * @return {@code true} if the file has a header
     */
    public boolean isHasHeader() {
        return hasHeader;
    }

    /**
     * Sets whether the first line holds the column names.
     *
     * @param hasHeader whether the first line holds the column names
     */
    public void setHasHeader(boolean hasHeader) {
        this.hasHeader = hasHeader;
    }

    /**
     * Returns the column names.
     *
     * @return the live array, or {@code null} if not set
     */
    public String[] getColumnNames() {
        return columnNames;
    }

    /**
     * Sets the column names and the number of columns.
     *
     * @param columnNames the names; must not be {@code null}, otherwise the
     *        result is unspecified
     */
    public void setColumnNames(String[] columnNames) {
        this.columnNames = columnNames;
        this.numColumns = columnNames.length;
    }

    /**
     * Returns the column types.
     *
     * @return the live array, or {@code null} if not set
     */
    public ColumnType[] getColumnTypes() {
        return columnTypes;
    }

    /**
     * Sets the column types.
     *
     * @param columnTypes the column types
     */
    public void setColumnTypes(ColumnType[] columnTypes) {
        this.columnTypes = columnTypes;
    }

    /**
     * Returns the number of columns: the length of the names array.
     *
     * @return the number of columns, 0 until names are set
     */
    public int getNumColumns() {
        return numColumns;
    }
        
    @Override
    public String toString() {
        return "CsvFormat{" + "delimiter=" + delimiter + ", hasHeader=" + hasHeader + ", columnNames=" + Arrays.toString(columnNames) + ", columnTypes=" + Arrays.toString(columnTypes) + '}';
    }
    
}