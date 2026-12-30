/**
 *  DeepNetts is pure Java Deep Learning Library with support for Backpropagation
 *  based learning and image recognition.
 *
 *  Copyright (C) 2017  Zoran Sevarac <sevarac@gmail.com>
 *
 *  This file is part of DeepNetts.
 *
 *  DeepNetts is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.package deepnetts.core;
 */

package deepnetts.util;

import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.layers.AbstractLayer;
import deepnetts.net.ConvolutionalNetwork;
import deepnetts.net.FeedForwardNetwork;
import deepnetts.net.Mode;
import deepnetts.net.NetworkType;
import deepnetts.net.NeuralNetwork;
import deepnetts.net.layers.ConvolutionalLayer;
import deepnetts.net.layers.DropoutLayer;
import deepnetts.net.layers.FullyConnectedLayer;
import deepnetts.net.layers.InputLayer;
import deepnetts.net.layers.LayerType;
import deepnetts.net.layers.MaxPoolingLayer;
import deepnetts.net.layers.OutputLayer;
import deepnetts.net.layers.SoftmaxOutputLayer;
import deepnetts.net.loss.LossType;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileNotFoundException;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Saves and loads networks: as Java serialization (architecture and
 * weights) or as JSON (architecture only).
 *
 * <pre>{@code
 * FileIO.writeToFile(network, "iris.dnet");      // or network.save(...)
 * FeedForwardNetwork loaded =
 *         FileIO.createFromFile("iris.dnet", FeedForwardNetwork.class);
 * }</pre>
 *
 * @implNote A loaded feed-forward network throws
 *           {@code NullPointerException} from {@code predict(float...)};
 *           use {@code predict(Tensor)}. Saving fails after
 *           multithreaded batch training. A large convolutional network in
 *           batch mode can be loaded only after
 *           {@link deepnetts.core.DeepNetts#setMaxThreads(int) setMaxThreads(1)}.
 * @since 4.0.0
 */
public class FileIO {

    /**
     * The usual file extension, {@code "dnet"}.
     */
    public static final String NETWORK_FILE_EXT = "dnet";

    /**
     * This class has only static utility methods so we don't need instances
     */
    private FileIO() { }

    /**
     * Saves a network with Java serialization.
     *
     * @param neuralNet the network; switched to
     *        <a href="https://www.deepnetts.com/cookbook/glossary/#inference">inference</a>
     *        mode first
     * @param fileName the file; overwritten if it exists
     * @throws IOException if the file can't be written
     */
    public static void writeToFile(NeuralNetwork neuralNet, String fileName) throws IOException {
        Mode previousMode = neuralNet.getMode();
        neuralNet.setMode(Mode.INFERENCE);
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(fileName))) {
            oos.writeObject(neuralNet);
        } finally {
            neuralNet.setMode(previousMode); // training continues in the mode it was in
        }
    }

    /**
     * Saves the architecture of a network as JSON; see {@link #toJson}.
     *
     * @param neuralNet the network
     * @param fileName the file; overwritten if it exists
     * @throws IOException if the file can't be written
     */
    public static void writeToFileAsJson(NeuralNetwork neuralNet, String fileName) throws IOException {
        String jsonStr = toJson(neuralNet);
        try (PrintWriter pw = new PrintWriter(new File(fileName))) {
            pw.print(jsonStr);
        }
    }

    /**
     * Loads a network saved with {@link #writeToFile}.
     *
     * @param <T> the network type
     * @param fileName the file
     * @param clazz the network class, for example
     *        {@code FeedForwardNetwork.class}
     * @return the network
     * @throws ClassCastException if the file holds another type
     * @throws ClassNotFoundException if a class in the file is unknown
     * @throws IOException if the file can't be read
     */
    public static <T> T createFromFile(String fileName, Class<T> clazz) throws IOException, ClassNotFoundException {
        T neuralNet;
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(fileName))) {
            neuralNet = clazz.cast(ois.readObject()) ;
        }
        return neuralNet;
    }
    
    /**
     * Loads a network saved with {@link #writeToFile}.
     *
     * @param <T> the network type
     * @param file the file
     * @param clazz the network class
     * @return the network
     * @throws ClassCastException if the file holds another type
     * @throws ClassNotFoundException if a class in the file is unknown
     * @throws IOException if the file can't be read
     */
    public static <T> T createFromFile(File file, Class<T> clazz) throws IOException, ClassNotFoundException {
        T neuralNet;
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(file))) {
            neuralNet = clazz.cast(ois.readObject()) ;
        }
        return neuralNet;
    }    

    /**
     * Loads a network saved with {@link #writeToFile}, of any type.
     *
     * @param file the file
     * @return the network
     * @throws ClassNotFoundException if a class in the file is unknown
     * @throws IOException if the file can't be read
     */
    public static NeuralNetwork createFromFile(File file) throws IOException, ClassNotFoundException {
        NeuralNetwork nnet;
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(file))) {
            nnet = (NeuralNetwork) ois.readObject();
        }
        return nnet;
    }


    /**
     * Returns the architecture of a network as JSON: network type, layers
     * and loss function.
     *
     * <p>Example for a small classifier (the text itself is on one line):
     * <pre>{@code
     * {"networkType":"FEEDFORWARD",
     *  "layers":[{"layerType":"INPUT","width":4},
     *            {"layerType":"FULLY_CONNECTED","width":5,"activation":"TANH"},
     *            {"layerType":"OUTPUT","width":3,"activation":"SOFTMAX"}],
     *  "lossFunction":"CROSS_ENTROPY"}
     * }</pre>
     *
     * @param nnet a feed-forward or convolutional network
     * @return the JSON text
     * @throws NullPointerException if the network has no loss function
     * @apiNote Weights and biases are not included: a network created from
     *          the JSON starts from new random weights.
     * @implNote Only input, convolutional, max pooling, fully connected and
     *           output layers are written. Any other layer, such as one you
     *           wrote yourself, is left out without a warning. Flatten layers
     *           are left out too, but the builder adds them again.
     */
    public static String  toJson(NeuralNetwork<?> nnet) {
        Map<String, Object> json = new LinkedHashMap<>();
        List<Object> layers = new ArrayList<>();

        InputLayer inputLayer= nnet.getInputLayer();

        Map<String, Object> inputLayerJson = new LinkedHashMap<>();
        inputLayerJson.put("layerType", LayerType.INPUT);
        inputLayerJson.put("width", inputLayer.getWidth());

        if (nnet instanceof ConvolutionalNetwork) { // only conv network has this
            inputLayerJson.put("height", inputLayer.getHeight());
            inputLayerJson.put("channels", inputLayer.getDepth());
         }
        layers.add(inputLayerJson);

        for(AbstractLayer layer : nnet.getLayers()){
            if (layer instanceof DropoutLayer) {
                continue; // dropout is used only in training
            }
            if (layer instanceof ConvolutionalLayer) {
                ConvolutionalLayer convLayer = (ConvolutionalLayer)layer;
                Map<String, Object> convLayerJson = new LinkedHashMap<>();
                convLayerJson.put("layerType", LayerType.CONVOLUTIONAL);
                convLayerJson.put("filterWidth", convLayer.getFilterWidth());
                convLayerJson.put("filterHeight", convLayer.getFilterHeight());
                convLayerJson.put("channels", convLayer.getDepth()); // channels
                convLayerJson.put("stride", convLayer.getStride());
                convLayerJson.put("activation", convLayer.getActivationType());
                layers.add(convLayerJson);
            } else if (layer instanceof MaxPoolingLayer) {
                MaxPoolingLayer maxPooling= (MaxPoolingLayer)layer;
                Map<String, Object> poolLayerJson = new LinkedHashMap<>();
                poolLayerJson.put("layerType", LayerType.MAXPOOLING);
                poolLayerJson.put("filterWidth", maxPooling.getFilterWidth());
                poolLayerJson.put("filterHeight", maxPooling.getFilterHeight());
                poolLayerJson.put("stride", maxPooling.getStride());
                layers.add(poolLayerJson);
            } else if (layer instanceof FullyConnectedLayer) {
                Map<String, Object> fullyConnLayerJson = new LinkedHashMap<>();
                fullyConnLayerJson.put("layerType", LayerType.FULLY_CONNECTED);
                fullyConnLayerJson.put("width", layer.getWidth());
                fullyConnLayerJson.put("activation", layer.getActivationType());
                //fullyConnLayerJson.put("weights", layer.getWeights());
                //fullyConnLayerJson.put("biases", layer.getBiases());
                layers.add(fullyConnLayerJson);
            } else if (layer instanceof OutputLayer) {
                Map<String, Object> outputLayerJson = new LinkedHashMap<>();
                outputLayerJson.put("layerType", LayerType.OUTPUT);
                outputLayerJson.put("width", layer.getWidth());
                outputLayerJson.put("activation", layer.getActivationType());
                //outputLayerJson.put("weights", layer.getWeights());
                //outputLayerJson.put("biases", layer.getBiases());
                layers.add(outputLayerJson);
            }
        }

        json.put("networkType", NetworkType.Of(nnet.getClass()));
        json.put("layers", layers);
        json.put("lossFunction", LossType.of(nnet.getLossFunction().getClass()));

        return Json.write(json);
    }

     /**
      * Builds a new, untrained network from JSON made by {@link #toJson}.
      *
      * <pre>{@code
      * String json = FileIO.toJson(network);
      * NeuralNetwork copy = FileIO.createFromJson(json); // new random weights
      * }</pre>
      *
      * @param jsonStr the JSON text
      * @return a {@link FeedForwardNetwork} or a {@link ConvolutionalNetwork}
      * @throws IllegalArgumentException if the text is not valid JSON, or an
      *         entry is missing or has the wrong type or an unknown name
      * @throws NullPointerException if {@code jsonStr} is {@code null}, or as
      *         described in {@link #createConvolutionalNetworkFromJson}
      * @throws RuntimeException if the network type is neither
      *         {@code FEEDFORWARD} nor {@code CONVOLUTIONAL}
      */
     public static NeuralNetwork createFromJson(String jsonStr) {
        return createFromJsonObject(asObject(Json.parse(jsonStr)));
     }

     /**
      * Builds a new, untrained network from a JSON file, such as one written
      * by {@link #writeToFileAsJson}. The file is read as UTF-8.
      *
      * @param file the file
      * @return a {@link FeedForwardNetwork} or a {@link ConvolutionalNetwork}
      * @throws FileNotFoundException if the file does not exist
      * @throws IllegalArgumentException if the file is not valid JSON, or an
      *         entry is missing or has the wrong type or an unknown name
      * @throws IOException if the file can't be read
      * @throws RuntimeException if the network type is neither
      *         {@code FEEDFORWARD} nor {@code CONVOLUTIONAL}
      * @see #createFromJson(String)
      */
     public static NeuralNetwork createFromJson(File file) throws FileNotFoundException, IOException {
         StringBuilder sb = new StringBuilder();
         try (BufferedReader br = new BufferedReader(new InputStreamReader(
                 new FileInputStream(file), StandardCharsets.UTF_8))) {
             String line;
             while((line = br.readLine()) != null) {
                 sb.append(line).append(System.lineSeparator());
             }
         }
         return createFromJson(sb.toString());
     }

    /**
     * Builds the network that the {@code "networkType"} entry names.
     *
     * @param jsonObj the parsed JSON
     * @return the network
     * @throws IllegalArgumentException if an entry is missing or has the
     *         wrong type or an unknown name
     * @throws RuntimeException if the network type is unknown
     */
    private static NeuralNetwork createFromJsonObject(Map<String, Object> jsonObj) {
       String networkType = getString(jsonObj, "networkType");

       if (networkType.equals(NetworkType.FEEDFORWARD.toString())) {
           return createFeedForwardNetworkFromJsonObject(jsonObj);
       } else if (networkType.equals(NetworkType.CONVOLUTIONAL.toString())) {
           return createConvolutionalNetworkFromJsonObject(jsonObj);
       }

       throw new RuntimeException("Unknown network type: "+networkType);
    }

    /**
     * Builds a new, untrained convolutional network from JSON made by
     * {@link #toJson}. The {@code "networkType"} entry is not checked.
     *
     * @param jsonStr the JSON text
     * @return the network
     * @throws DeepNettsException if the loss is {@code CROSS_ENTROPY}, there
     *         is one output, and its activation is not {@code SIGMOID}
     * @throws IllegalArgumentException if the text is not valid JSON, or an
     *         entry is missing or has the wrong type or an unknown name
     * @throws NullPointerException if {@code jsonStr} is {@code null}, or the
     *         activation of the output layer is neither {@code SIGMOID} nor
     *         {@code SOFTMAX}
     * @implNote A convolutional network for regression, with a
     *           {@code LINEAR} output layer, can be written with
     *           {@code toJson} but not read back: the output layer is not
     *           added, and setting the loss function then throws the
     *           {@code NullPointerException}.
     */
    public static ConvolutionalNetwork createConvolutionalNetworkFromJson(String jsonStr) {
        return createConvolutionalNetworkFromJsonObject(asObject(Json.parse(jsonStr)));
    }

    /**
     * Builds a convolutional network from the {@code "layers"} and
     * {@code "lossFunction"} entries of parsed JSON.
     *
     * @param jsonObj the parsed JSON
     * @return the network
     */
    private static ConvolutionalNetwork createConvolutionalNetworkFromJsonObject(Map<String, Object> jsonObj) {
        // switch network type here and use corresponding builder
        ConvolutionalNetwork.Builder builder = new ConvolutionalNetwork.Builder();

        int width, height, channels, filterWidth, filterHeight, stride;
        String activation;

        for(Object jsonLayerObject : getArray(jsonObj, "layers")) {
            Map<String, Object> layerObj = asObject(jsonLayerObject);

            switch(LayerType.valueOf( getString(layerObj, "layerType").toUpperCase() ) ) {
                case INPUT :
                        width = getInt(layerObj, "width");
                        height = getInt(layerObj, "height");
                        channels = getInt(layerObj, "channels");
                        builder.addInputLayer(width, height, channels);
                break;
                case CONVOLUTIONAL :
                        filterWidth = getInt(layerObj, "filterWidth");
                        filterHeight = getInt(layerObj, "filterHeight");
                        stride = getInt(layerObj, "stride");
                        channels = getInt(layerObj, "channels");
                        activation = getString(layerObj, "activation").toUpperCase();


                        // todo: add biases from json too

                        builder.addConvolutionalLayer(channels, filterWidth, filterHeight, stride, ActivationType.valueOf(activation));
                break;
                case MAXPOOLING :
                        filterWidth = getInt(layerObj, "filterWidth");
                        filterHeight = getInt(layerObj, "filterHeight");
                        stride = getInt(layerObj, "stride");
                        builder.addMaxPoolingLayer(filterWidth, filterHeight, stride);
                break;
                case FULLY_CONNECTED :
                        width = getInt(layerObj, "width");
                        activation = getString(layerObj, "activation").toUpperCase();
                        builder.addFullyConnectedLayer(width, ActivationType.valueOf(activation));
                break;
                case OUTPUT :
                        width = getInt(layerObj, "width");
                        activation = getString(layerObj, "activation").toUpperCase();

                        // ova logika je resena u lossFunction(LossType lossType) a i trebalo bi da ga u potpunosti resava kod ispod sa  String lossFunction = getString(jsonObj, "lossFunction");
                        if (activation.equals(ActivationType.SIGMOID.toString())) {
                            builder.addOutputLayer(width, OutputLayer.class); // ovde mora d abude sigmoid
                            //builder.lossFunction(BinaryCrossEntropyLoss.class);
                            builder.lossFunction(LossType.CROSS_ENTROPY);
                        } else if (activation.equals(ActivationType.SOFTMAX.toString())) {
                            builder.addOutputLayer(width, SoftmaxOutputLayer.class);
                            //builder.lossFunction(CrossEntropyLoss.class);
                            builder.lossFunction(LossType.CROSS_ENTROPY);
                        }
                break;
            }
        }

        // set loss function
        String lossFunction = getString(jsonObj, "lossFunction");
        builder.lossFunction(LossType.valueOf(lossFunction));

        return builder.build();
    }

    /**
     * Builds a new, untrained feed-forward network from JSON made by
     * {@link #toJson}. The {@code "networkType"} entry is not checked, and
     * convolutional and max pooling layers are skipped.
     *
     * @param jsonStr the JSON text
     * @return the network
     * @throws IllegalArgumentException if the text is not valid JSON, or an
     *         entry is missing or has the wrong type or an unknown name
     * @throws NullPointerException if {@code jsonStr} is {@code null}, or
     *         there is no output layer
     */
    public static FeedForwardNetwork createFeedForwardNetworkFromJson(String jsonStr) {
        return createFeedForwardNetworkFromJsonObject(asObject(Json.parse(jsonStr)));
    }

    /**
     * Builds a feed-forward network from the {@code "layers"} and
     * {@code "lossFunction"} entries of parsed JSON.
     *
     * @param jsonObj the parsed JSON
     * @return the network
     */
    private static FeedForwardNetwork createFeedForwardNetworkFromJsonObject(Map<String, Object> jsonObj) {
        FeedForwardNetwork.Builder builder = new FeedForwardNetwork.Builder();

        int width;
        String activation;

        for(Object jsonLayerObject : getArray(jsonObj, "layers")) {
            Map<String, Object> layerObj = asObject(jsonLayerObject);

            switch(LayerType.valueOf( getString(layerObj, "layerType").toUpperCase() ) ) {
                case INPUT :
                        width = getInt(layerObj, "width");
                        builder.addInputLayer(width);
                break;
                case FULLY_CONNECTED :
                        width = getInt(layerObj, "width");
                        activation = getString(layerObj, "activation").toUpperCase();
                        builder.addFullyConnectedLayer(width, ActivationType.valueOf(activation));
                break;
                case OUTPUT :
                        width = getInt(layerObj, "width");
                        activation = getString(layerObj, "activation").toUpperCase();
                        builder.addOutputLayer(width, ActivationType.valueOf(activation));
                break;
            }
        }

        // set loss function
        String lossFunction = getString(jsonObj, "lossFunction");
        builder.lossFunction(LossType.valueOf(lossFunction));

        return builder.build();
    }

    /**
     * Returns a parsed value as a JSON object.
     *
     * @param value a value returned by {@link Json#parse(String)}
     * @return the same map (not a copy)
     * @throws IllegalArgumentException if the value is not a JSON object
     */
    @SuppressWarnings("unchecked")
    private static Map<String, Object> asObject(Object value) {
        if (value instanceof Map) {
            return (Map<String, Object>) value;
        }
        throw new IllegalArgumentException("Expected a JSON object, found: " + value);
    }

    /**
     * Returns an entry that must be a JSON array.
     *
     * @param obj the JSON object
     * @param key the key of the entry
     * @return the list in the entry (not a copy)
     * @throws IllegalArgumentException if the entry is missing or is not an
     *         array
     */
    @SuppressWarnings("unchecked")
    private static List<Object> getArray(Map<String, Object> obj, String key) {
        Object value = obj.get(key);
        if (value instanceof List) {
            return (List<Object>) value;
        }
        throw new IllegalArgumentException("\"" + key + "\" is missing or is not a JSON array");
    }

    /**
     * Returns an entry that must be a string.
     *
     * @param obj the JSON object
     * @param key the key of the entry
     * @return the string
     * @throws IllegalArgumentException if the entry is missing or is not a
     *         string
     */
    private static String getString(Map<String, Object> obj, String key) {
        Object value = obj.get(key);
        if (value instanceof String) {
            return (String) value;
        }
        throw new IllegalArgumentException("\"" + key + "\" is missing or is not a string");
    }

    /**
     * Returns an entry that must be a whole number. A number written with a
     * fraction, such as {@code 4.0}, is not accepted.
     *
     * @param obj the JSON object
     * @param key the key of the entry
     * @return the number
     * @throws IllegalArgumentException if the entry is missing, is not a
     *         whole number, or does not fit in an {@code int}
     */
    private static int getInt(Map<String, Object> obj, String key) {
        Object value = obj.get(key);
        if (value instanceof Integer) {
            return (Integer) value;
        }
        throw new IllegalArgumentException("\"" + key + "\" is missing or is not a whole number");
    }
}
