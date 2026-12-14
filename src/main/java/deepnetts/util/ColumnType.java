package deepnetts.util;

/**
 * The kind of values in a CSV column, as guessed by
 * {@link deepnetts.data.DataSets#detectCsvFormat}.
 *
 * @since 4.0.0
 */
public enum ColumnType {
    BINARY, DECIMAL, INTEGER, ENUM, STRING;
}
