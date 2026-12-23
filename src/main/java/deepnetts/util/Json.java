package deepnetts.util;

import java.lang.reflect.Array;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Reads and writes JSON text, using ordinary Java maps, lists, strings and
 * numbers. {@link FileIO} uses it to save the architecture of a network, and
 * {@link deepnetts.net.train.TrainingResult} to describe a training run.
 *
 * <pre>{@code
 * Map<String, Object> layer = new LinkedHashMap<>();
 * layer.put("layerType", LayerType.OUTPUT);
 * layer.put("width", 3);
 * String text = Json.write(layer);    // {"layerType":"OUTPUT","width":3}
 *
 * Map<?, ?> copy = (Map<?, ?>) Json.parse(text);
 * copy.get("width");                  // 3, an Integer
 * copy.get("layerType");              // "OUTPUT", a String
 * }</pre>
 *
 * <table class="striped">
 *   <caption>What each JSON value becomes in Java</caption>
 *   <thead>
 *     <tr><th scope="col">JSON</th>
 *         <th scope="col">Result of {@link #parse(String)}</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row">object</th>
 *         <td>{@code LinkedHashMap}, with the keys in the order of the
 *             text</td></tr>
 *     <tr><th scope="row">array</th><td>{@code ArrayList}</td></tr>
 *     <tr><th scope="row">string</th><td>{@code String}</td></tr>
 *     <tr><th scope="row">whole number, such as {@code 3}</th>
 *         <td>{@code Integer} if it fits, else {@code Long}, else
 *             {@code Double}</td></tr>
 *     <tr><th scope="row">number with a fraction or an exponent, such as
 *             {@code 3.0} or {@code 1e3}; also {@code -0}</th>
 *         <td>{@code Double}</td></tr>
 *     <tr><th scope="row">{@code true}, {@code false}</th>
 *         <td>{@code Boolean}</td></tr>
 *     <tr><th scope="row">{@code null}</th><td>{@code null}</td></tr>
 *   </tbody>
 * </table>
 *
 * @apiNote Writing a value and reading it back does not always give the same
 *          types: a {@code Float} comes back as a {@code Double}, an enum
 *          constant as a {@code String}, an array as a {@code List}, and
 *          {@code NaN} as {@code null}.
 * @since 4.0.5
 */
public final class Json {

    /**
     * The deepest nesting that {@link #parse(String)} and
     * {@link #write(Object)} accept: a value can be inside at most 64 objects
     * and arrays. The limit stops very deep text, or a map or list that
     * contains itself, from overflowing the stack.
     */
    public static final int MAX_DEPTH = 64;

    /**
     * Not used: this class has only static methods.
     */
    private Json() { }

    /**
     * Reads one JSON value from the given text. The class description lists
     * the Java type of each kind of value.
     *
     * <p>The text must be strict JSON: comments, single quotes, trailing
     * commas, duplicate keys and text after the value are errors. Spaces,
     * tabs and line breaks around values are skipped.
     *
     * @param text the JSON text
     * @return the value; {@code null} if the text is {@code null} in JSON.
     *         Maps and lists are new and can be changed.
     * @throws IllegalArgumentException if the text is not valid JSON, is
     *         nested deeper than {@link #MAX_DEPTH}, or has a number too
     *         large for a {@code double}; the message gives the position,
     *         starting at 0, where reading stopped
     * @throws NullPointerException if {@code text} is {@code null}
     */
    public static Object parse(String text) {
        Objects.requireNonNull(text, "text");
        Parser parser = new Parser(text);
        parser.skipWhitespace();
        Object value = parser.readValue(0);
        parser.skipWhitespace();
        if (parser.pos != text.length()) {
            throw parser.error("Unexpected text after the JSON value");
        }
        return value;
    }

    /**
     * Returns the given value as JSON text, on one line and without spaces
     * between values.
     *
     * <ul>
     *   <li>A {@code Map} becomes an object, with the entries in the map's
     *       own order. Use a {@code LinkedHashMap} to choose the order.
     *   <li>An {@code Iterable}, such as a list, or an array becomes an
     *       array.
     *   <li>{@code NaN} and infinite values become {@code null}, because JSON
     *       has no way to write them.
     *   <li>An enum constant becomes its {@code name()}, not its
     *       {@code toString()}.
     *   <li>An object of any other class becomes a string, the result of its
     *       {@code toString()}.
     * </ul>
     *
     * @param value the value to write, or {@code null}
     * @return the JSON text
     * @throws IllegalArgumentException if the value is nested deeper than
     *         {@link #MAX_DEPTH}, for example a list that contains itself
     */
    public static String write(Object value) {
        StringBuilder sb = new StringBuilder();
        writeValue(sb, value, 0);
        return sb.toString();
    }

    /**
     * Appends any value, choosing the JSON form by its class.
     *
     * @param sb the text to append to
     * @param value the value, or {@code null}
     * @param depth the number of objects and arrays around the value
     * @throws IllegalArgumentException if {@code depth} is greater than
     *         {@link #MAX_DEPTH}
     */
    private static void writeValue(StringBuilder sb, Object value, int depth) {
        if (depth > MAX_DEPTH) {
            throw new IllegalArgumentException(
                    "Value is nested more than " + MAX_DEPTH + " levels deep");
        }
        switch (value) {
            case null -> sb.append("null");
            case String text -> writeString(sb, text);
            case Boolean flag -> sb.append(flag);
            case Double number -> writeDecimal(sb, number);
            case Float number -> writeDecimal(sb, number);
            case Number number -> sb.append(number);
            case Enum<?> constant -> writeString(sb, constant.name());
            case Map<?, ?> map -> writeMap(sb, map, depth);
            case Iterable<?> items -> writeList(sb, items, depth);
            default -> {
                if (value.getClass().isArray()) {
                    writeArray(sb, value, depth);
                } else {
                    writeString(sb, value.toString());
                }
            }
        }
    }

    /**
     * Appends a {@code Float} or {@code Double}, or {@code null} if it is
     * {@code NaN} or infinite.
     *
     * @param sb the text to append to
     * @param number the number
     */
    private static void writeDecimal(StringBuilder sb, Number number) {
        double value = number.doubleValue();
        boolean finite = !Double.isNaN(value) && !Double.isInfinite(value);
        sb.append(finite ? number.toString() : "null");
    }

    /**
     * Appends a map as a JSON object. Keys that are not strings are converted
     * with {@code String.valueOf}.
     *
     * @param sb the text to append to
     * @param map the map
     * @param depth the number of objects and arrays around the map
     */
    private static void writeMap(StringBuilder sb, Map<?, ?> map, int depth) {
        sb.append('{');
        boolean first = true;
        for (Map.Entry<?, ?> entry : map.entrySet()) {
            if (!first) {
                sb.append(',');
            }
            first = false;
            writeString(sb, String.valueOf(entry.getKey()));
            sb.append(':');
            writeValue(sb, entry.getValue(), depth + 1);
        }
        sb.append('}');
    }

    /**
     * Appends a list, or any other {@code Iterable}, as a JSON array.
     *
     * @param sb the text to append to
     * @param items the items
     * @param depth the number of objects and arrays around the list
     */
    private static void writeList(StringBuilder sb, Iterable<?> items, int depth) {
        sb.append('[');
        boolean first = true;
        for (Object item : items) {
            if (!first) {
                sb.append(',');
            }
            first = false;
            writeValue(sb, item, depth + 1);
        }
        sb.append(']');
    }

    /**
     * Appends a Java array as a JSON array. It reads the array by reflection,
     * so arrays of primitives, such as {@code float[]}, work too.
     *
     * @param sb the text to append to
     * @param array the array
     * @param depth the number of objects and arrays around the array
     */
    private static void writeArray(StringBuilder sb, Object array, int depth) {
        sb.append('[');
        int length = Array.getLength(array);
        for (int i = 0; i < length; i++) {
            if (i > 0) {
                sb.append(',');
            }
            writeValue(sb, Array.get(array, i), depth + 1);
        }
        sb.append(']');
    }

    /**
     * Appends a string in double quotes, with special characters escaped.
     *
     * <p>The Unicode line and paragraph separators are escaped too. JSON
     * allows them as they are, but older JavaScript does not.
     *
     * @param sb the text to append to
     * @param s the string
     */
    private static void writeString(StringBuilder sb, String s) {
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"':  sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\b': sb.append("\\b"); break;
                case '\f': sb.append("\\f"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20 || c == '\u2028' || c == '\u2029') {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        sb.append('"');
    }

    /**
     * Reads JSON text from left to right, one method per kind of value. Each
     * method starts at the current position and leaves it just after what it
     * read. All of them throw {@link IllegalArgumentException} for invalid
     * JSON.
     */
    private static final class Parser {

        /**
         * The text to read.
         */
        private final String s;

        /**
         * The index of the next character to read.
         */
        private int pos;

        /**
         * Creates a parser at the start of the given text.
         *
         * @param s the text to read
         */
        Parser(String s) {
            this.s = s;
        }

        /**
         * Reads a value of any kind, chosen by its first character. Skip
         * white space before calling it.
         *
         * @param depth the number of objects and arrays around the value
         * @return the value, or {@code null} for a JSON {@code null}
         */
        Object readValue(int depth) {
            if (depth > MAX_DEPTH) {
                throw error("JSON is nested more than " + MAX_DEPTH + " levels deep");
            }
            if (pos >= s.length()) {
                throw error("Unexpected end of JSON");
            }
            char c = s.charAt(pos);
            switch (c) {
                case '{': return readObject(depth);
                case '[': return readArray(depth);
                case '"': return readString();
                case 't': readWord("true"); return Boolean.TRUE;
                case 'f': readWord("false"); return Boolean.FALSE;
                case 'n': readWord("null"); return null;
                default:
                    if (c == '-' || (c >= '0' && c <= '9')) {
                        return readNumber();
                    }
                    throw error("Unexpected character '" + c + "'");
            }
        }

        /**
         * Reads an object. The current character must be the opening brace.
         * A key that appears twice is an error.
         *
         * @param depth the number of objects and arrays around this object
         * @return a new map, with the keys in the order of the text
         */
        Map<String, Object> readObject(int depth) {
            pos++;
            Map<String, Object> map = new LinkedHashMap<>();
            skipWhitespace();
            if (next('}')) {
                return map;
            }
            do {
                skipWhitespace();
                if (pos >= s.length() || s.charAt(pos) != '"') {
                    throw error("Expected a key in double quotes");
                }
                String key = readString();
                if (map.containsKey(key)) {
                    throw error("Duplicate key \"" + key + "\"");
                }
                skipWhitespace();
                expect(':');
                skipWhitespace();
                map.put(key, readValue(depth + 1));
                skipWhitespace();
            } while (next(','));
            expect('}');
            return map;
        }

        /**
         * Reads an array. The current character must be the opening bracket.
         *
         * @param depth the number of objects and arrays around this array
         * @return a new list
         */
        List<Object> readArray(int depth) {
            pos++;
            List<Object> list = new ArrayList<>();
            skipWhitespace();
            if (next(']')) {
                return list;
            }
            do {
                skipWhitespace();
                list.add(readValue(depth + 1));
                skipWhitespace();
            } while (next(','));
            expect(']');
            return list;
        }

        /**
         * Reads a string. The current character must be the opening quote.
         *
         * @return the string, without the quotes and with escapes replaced
         */
        String readString() {
            pos++;
            StringBuilder sb = new StringBuilder();
            while (true) {
                char c = readChar("Unterminated string");
                if (c == '"') {
                    return sb.toString();
                }
                if (c < 0x20) {
                    throw error("Control character in string");
                }
                sb.append(c == '\\' ? readEscape() : c);
            }
        }

        /**
         * Reads the rest of an escape, after the backslash.
         *
         * @return the character that the escape stands for
         */
        private char readEscape() {
            char e = readChar("Unterminated string");
            return switch (e) {
                case '"', '\\', '/' -> e;
                case 'b' -> '\b';
                case 'f' -> '\f';
                case 'n' -> '\n';
                case 'r' -> '\r';
                case 't' -> '\t';
                case 'u' -> readUnicodeEscape();
                default -> throw error("Bad escape \\" + e);
            };
        }

        /**
         * Reads the four hexadecimal digits of a Unicode escape.
         *
         * @return the character with that code
         * @implNote {@code Character.digit} also accepts digits outside
         *           ASCII, such as full-width ones, which JSON does not allow.
         */
        private char readUnicodeEscape() {
            if (pos + 4 > s.length()) {
                throw error("Bad \\u escape");
            }
            int code = 0;
            for (int i = 0; i < 4; i++) {
                int digit = Character.digit(s.charAt(pos++), 16);
                if (digit < 0) {
                    throw error("Bad \\u escape");
                }
                code = code * 16 + digit;
            }
            return (char) code;
        }

        /**
         * Reads one character.
         *
         * @param messageAtEnd the error message if there is no more text
         * @return the character
         */
        private char readChar(String messageAtEnd) {
            if (pos >= s.length()) {
                throw error(messageAtEnd);
            }
            return s.charAt(pos++);
        }

        /**
         * Reads a number.
         *
         * @return an {@code Integer} or {@code Long} for a whole number that
         *         fits, otherwise a {@code Double}. {@code -0} is a
         *         {@code Double}, because an {@code Integer} would lose the
         *         sign.
         */
        Number readNumber() {
            int start = pos;
            boolean wholeNumber = skipNumber();
            String text = s.substring(start, pos);
            if (wholeNumber && !text.equals("-0")) {
                try {
                    long n = Long.parseLong(text);
                    if (n >= Integer.MIN_VALUE && n <= Integer.MAX_VALUE) {
                        return (int) n;
                    }
                    return n;
                } catch (NumberFormatException tooBig) {
                }
            }
            double d = Double.parseDouble(text);
            if (Double.isInfinite(d)) {
                throw error("Number out of range");
            }
            return d;
        }

        /**
         * Moves past a number and checks its form. After a leading zero it
         * reads no more digits of the whole part, so {@code 01} is not
         * accepted as a number.
         *
         * @return whether the number has neither a fraction nor an exponent
         */
        private boolean skipNumber() {
            next('-');
            if (next('0')) {
            } else if (!readDigits()) {
                throw error("Bad number");
            }
            boolean wholeNumber = true;
            if (next('.')) {
                wholeNumber = false;
                if (!readDigits()) {
                    throw error("Bad number");
                }
            }
            if (next('e') || next('E')) {
                wholeNumber = false;
                if (!next('+')) {
                    next('-');
                }
                if (!readDigits()) {
                    throw error("Bad number");
                }
            }
            return wholeNumber;
        }

        /**
         * Moves past the digits 0 to 9 at the current position.
         *
         * @return whether there was at least one digit
         */
        private boolean readDigits() {
            int start = pos;
            while (pos < s.length() && s.charAt(pos) >= '0' && s.charAt(pos) <= '9') {
                pos++;
            }
            return pos > start;
        }

        /**
         * Moves past the given word, which must be at the current position.
         *
         * @param word the word: {@code true}, {@code false} or {@code null}
         */
        private void readWord(String word) {
            if (!s.startsWith(word, pos)) {
                throw error("Unexpected character '" + s.charAt(pos) + "'");
            }
            pos += word.length();
        }

        /**
         * Moves past spaces, tabs and line breaks, the only white space that
         * JSON allows.
         */
        void skipWhitespace() {
            while (pos < s.length()) {
                char c = s.charAt(pos);
                if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                    return;
                }
                pos++;
            }
        }

        /**
         * Moves past the given character if it is the next one.
         *
         * @param c the character
         * @return whether it was there; if not, the position does not change
         */
        private boolean next(char c) {
            if (pos < s.length() && s.charAt(pos) == c) {
                pos++;
                return true;
            }
            return false;
        }

        /**
         * Moves past the given character, which must be the next one.
         *
         * @param c the character
         */
        private void expect(char c) {
            if (!next(c)) {
                throw error("Expected '" + c + "'");
            }
        }

        /**
         * Creates an exception with the current position added to the
         * message. The caller throws it.
         *
         * @param message what is wrong
         * @return a new exception
         */
        IllegalArgumentException error(String message) {
            return new IllegalArgumentException(message + " at position " + pos);
        }
    }
}
