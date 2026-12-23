package deepnetts.net.train;

import deepnetts.util.DeepNettsException;
import java.io.Serializable;
import java.util.Arrays;

/**
 * How much the samples of each class count in training. Use it for
 * <a href="https://www.deepnetts.com/cookbook/glossary/#classification">classification</a> when some classes have
 * far fewer samples than others: without weights, a network can reach a low
 * loss by almost always predicting the largest class.
 *
 * <p>In each training step, the output error of a sample is multiplied by the
 * weight of its class. A sample of a class with weight 2 changes the network
 * as if its error were twice as large. Predictions are not multiplied by
 * anything.
 *
 * <table class="striped">
 *   <caption>Ways to choose the weights, with an example of 200 samples of
 *       class 0 and 20 samples of class 1</caption>
 *   <thead>
 *     <tr><th scope="col">Method</th><th scope="col">Weight of a class with
 *         {@code n} samples</th><th scope="col">Example</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row">{@link #sqrtBalanced()}</th>
 *         <td>proportional to {@code 1 / sqrt(n)}</td>
 *         <td>0.84 and 2.64</td></tr>
 *     <tr><th scope="row">{@link #balanced()}</th>
 *         <td>proportional to {@code 1 / n}</td>
 *         <td>0.55 and 5.5</td></tr>
 *     <tr><th scope="row">{@link #of(float...) of(1f, 5f)}</th>
 *         <td>the given number</td>
 *         <td>1 and 5</td></tr>
 *     <tr><th scope="row">{@link #none()}</th>
 *         <td>no weights</td>
 *         <td>all samples count the same</td></tr>
 *   </tbody>
 * </table>
 *
 * <pre>{@code
 * net.getTrainer().setClassWeights(ClassWeights.balanced());
 * net.train(trainingSet);
 * }</pre>
 *
 * <p>The weights are computed from the training set each time training
 * starts, so one {@code ClassWeights} can be used for several networks and
 * data sets. It cannot be changed after it is created.
 *
 * @apiNote You often don't need this class: if you choose nothing, the trainer
 *          uses {@link #sqrtBalanced()} by itself when the largest class has
 *          at least 5 times as many samples as the smallest. Use
 *          {@link #none()} to prevent that.
 * @see BackpropagationTrainer#setClassWeights(ClassWeights)
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#recall">Glossary: recall</a>
 * @since 4.0.5
 */
public final class ClassWeights implements Serializable {

    private static final long serialVersionUID = 1L;

    /**
     * How many times larger than the smallest class the largest one must be
     * for the classes to count as imbalanced.
     */
    private static final int IMBALANCE_RATIO = 5;

    /**
     * The largest weight that {@link #sqrtBalanced()} gives, as a multiple of
     * the weight of the largest class.
     */
    private static final float MAX_RATIO = 10;

    /**
     * The ways to choose the weights, one for each factory method.
     */
    private enum Kind { SQRT_BALANCED, BALANCED, MANUAL, NONE }

    /**
     * The way the weights are chosen.
     *
     * @serial
     */
    private final Kind kind;

    /**
     * The weights given to {@link #of(float...)}, or {@code null} for the
     * other kinds.
     *
     * @serial
     */
    private final float[] manualWeights;

    /**
     * Creates class weights. Use one of the static methods.
     *
     * @param kind the way to choose the weights
     * @param manualWeights the weights for {@code MANUAL}, stored and not
     *        copied, or {@code null}
     */
    private ClassWeights(Kind kind, float[] manualWeights) {
        this.kind = kind;
        this.manualWeights = manualWeights;
    }

    /**
     * Returns weights that favor small classes moderately: a class with
     * {@code n} samples gets a weight proportional to {@code 1 / sqrt(n)}. A
     * class with 100 times fewer samples than another gets a weight 10 times
     * larger.
     *
     * <p>No weight is more than 10 times the weight of the largest class, so
     * that a few samples of a very rare class can't dominate training. The
     * weights are scaled so that their average over all samples is 1, which
     * keeps the learning rate as effective as without weights.
     *
     * @return the class weights
     */
    public static ClassWeights sqrtBalanced() {
        return new ClassWeights(Kind.SQRT_BALANCED, null);
    }

    /**
     * Returns weights that make every class count the same in total: a class
     * with {@code n} samples gets a weight proportional to {@code 1 / n}. The
     * weights are scaled so that their average over all samples is 1.
     *
     * @return the class weights
     * @apiNote The weights have no upper limit. If a class has only a few
     *          samples, each of them gets a very large weight, which can make
     *          training unstable. {@link #sqrtBalanced()} is safer then.
     */
    public static ClassWeights balanced() {
        return new ClassWeights(Kind.BALANCED, null);
    }

    /**
     * Returns the given weights, one for each class. Use it when some mistakes
     * cost more than others, whatever the class sizes.
     *
     * <pre>{@code
     * ClassWeights.of(1f, 5f);  // class 0 counts once, class 1 five times
     * }</pre>
     *
     * @param weights the weights, in the order of the network's outputs; for
     *        a network with one output, the weight of class 0 (target 0) and
     *        then of class 1 (target 1). The array is copied.
     * @return the class weights
     * @throws IllegalArgumentException if {@code weights} is {@code null} or
     *         has fewer than 2 numbers, or if a weight is not positive, is
     *         infinite or is {@code NaN}
     * @apiNote These weights are not scaled. Large ones also make the weight
     *          changes of the network larger, as a higher learning rate does.
     *          The number of weights is checked only when training starts.
     */
    public static ClassWeights of(float... weights) {
        if (weights == null || weights.length < 2) {
            throw new IllegalArgumentException("Class weights need a weight for each class, at least 2!");
        }
        for (float weight : weights) {
            if (!(weight > 0) || Float.isInfinite(weight)) {
                throw new IllegalArgumentException("Class weight must be a positive number, got " + weight + "!");
            }
        }
        return new ClassWeights(Kind.MANUAL, weights.clone());
    }

    /**
     * Returns a choice of no weights: all samples count the same, even if the
     * classes are imbalanced.
     *
     * @return the class weights
     */
    public static ClassWeights none() {
        return new ClassWeights(Kind.NONE, null);
    }

    /**
     * Returns the weight of each class for a training set.
     *
     * @param samplesPerClass the number of samples of each class
     * @return a new array with one weight per class, or {@code null} for
     *         {@link #none()}
     * @throws IllegalArgumentException if the weights were given with
     *         {@link #of(float...)} and there are more or fewer of them than
     *         classes
     */
    float[] compute(int[] samplesPerClass) {
        switch (kind) {
            case SQRT_BALANCED:
                return inverseClassSize(samplesPerClass, 0.5, MAX_RATIO);
            case BALANCED:
                return inverseClassSize(samplesPerClass, 1, Float.POSITIVE_INFINITY);
            case MANUAL:
                return manualWeightsFor(samplesPerClass.length);
            case NONE:
                return null;
            default:
                throw new DeepNettsException("Unknown class weights: " + kind + "!");
        }
    }

    /**
     * Returns whether the largest class has at least 5 times as many samples
     * as the smallest. Classes without samples are ignored.
     *
     * @param samplesPerClass the number of samples of each class; at least one
     *        must be greater than 0, otherwise the result is unspecified
     * @return whether the classes are imbalanced
     */
    static boolean isImbalanced(int[] samplesPerClass) {
        int smallest = Integer.MAX_VALUE, largest = 0;
        for (int count : samplesPerClass) {
            if (count == 0) continue;
            smallest = Math.min(smallest, count);
            largest = Math.max(largest, count);
        }
        return largest >= (long) IMBALANCE_RATIO * smallest;
    }

    /**
     * Returns weights proportional to {@code 1 / n^exponent}, where {@code n}
     * is the number of samples of the class, scaled so that their average over
     * all samples is 1.
     *
     * @param samplesPerClass the number of samples of each class
     * @param exponent how strongly small classes are favored: 1 for the full
     *        formula, 0.5 for the square root
     * @param maxRatio the largest weight, as a multiple of the weight of the
     *        largest class
     * @return a new array with one weight per class; 1 for a class without
     *         samples
     */
    private static float[] inverseClassSize(int[] samplesPerClass, double exponent, float maxRatio) {
        int largest = 0;
        for (int count : samplesPerClass) {
            largest = Math.max(largest, count);
        }
        double maxWeight = maxRatio * Math.pow(largest, -exponent);
        double[] weights = new double[samplesPerClass.length];
        for (int c = 0; c < weights.length; c++) {
            if (samplesPerClass[c] == 0) continue;
            weights[c] = Math.min(Math.pow(samplesPerClass[c], -exponent), maxWeight);
        }
        return scaleToMeanOne(weights, samplesPerClass);
    }

    /**
     * Scales weights so that their average over all samples, not over the
     * classes, is 1.
     *
     * @param weights the weight of each class
     * @param samplesPerClass the number of samples of each class
     * @return a new array with the scaled weights; 1 for a class without
     *         samples
     */
    private static float[] scaleToMeanOne(double[] weights, int[] samplesPerClass) {
        long samples = 0;
        double weightedSamples = 0;
        for (int c = 0; c < weights.length; c++) {
            samples += samplesPerClass[c];
            weightedSamples += samplesPerClass[c] * weights[c];
        }
        double scale = samples / weightedSamples;
        float[] scaled = new float[weights.length];
        for (int c = 0; c < weights.length; c++) {
            scaled[c] = (samplesPerClass[c] == 0) ? 1 : (float) (weights[c] * scale);
        }
        return scaled;
    }

    /**
     * Returns the method call that creates these class weights, such as
     * {@code ClassWeights.balanced()} or {@code ClassWeights.of(1.0, 5.0)}.
     *
     * @return the description
     */
    @Override
    public String toString() {
        switch (kind) {
            case SQRT_BALANCED:
                return "ClassWeights.sqrtBalanced()";
            case BALANCED:
                return "ClassWeights.balanced()";
            case MANUAL:
                return "ClassWeights.of" + Arrays.toString(manualWeights).replace('[', '(').replace(']', ')');
            case NONE:
                return "ClassWeights.none()";
            default:
                throw new DeepNettsException("Unknown class weights: " + kind + "!");
        }
    }

    /**
     * Returns the weights given to {@link #of(float...)}, after checking that
     * there is one for each class.
     *
     * @param classCount the number of classes
     * @return a copy of the weights
     * @throws IllegalArgumentException if the number of weights is not
     *         {@code classCount}
     */
    private float[] manualWeightsFor(int classCount) {
        if (manualWeights.length != classCount) {
            throw new IllegalArgumentException("Expected " + classCount + " class weights, one for each class, but got "
                    + manualWeights.length + "!");
        }
        return manualWeights.clone();
    }
}
