/**
 * Optimizers: they turn each weight's gradient into the change that
 * training adds to that weight.
 *
 * <p>Backpropagation finds the <a href="https://www.deepnetts.com/cookbook/glossary/#gradient">gradient</a> of the
 * loss for every weight: which direction makes the loss bigger, and how
 * steeply. An <a href="https://www.deepnetts.com/cookbook/glossary/#optimizer">optimizer</a> decides how far to
 * step the other way. The simplest rule is
 * <a href="https://www.deepnetts.com/cookbook/glossary/#gradient-descent">gradient descent</a>,
 * {@code change = -learningRate * gradient}; the others remember earlier
 * gradients to step more cleverly.
 *
 * <table class="striped">
 *   <caption>Choosing an optimizer</caption>
 *   <thead>
 *     <tr><th scope="col">{@code OptimizerType}</th>
 *         <th scope="col">Idea</th>
 *         <th scope="col">Typical learning rate</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row">{@code SGD}</th>
 *         <td>step against the gradient (the default)</td>
 *         <td>0.01 to 0.1</td></tr>
 *     <tr><th scope="row">{@code MOMENTUM}</th>
 *         <td>also keep part of the previous step</td>
 *         <td>0.01, momentum 0.9</td></tr>
 *     <tr><th scope="row">{@code ADAGRAD}</th>
 *         <td>smaller steps for weights that already moved a lot</td>
 *         <td>0.01</td></tr>
 *     <tr><th scope="row">{@code RMSPROP}</th>
 *         <td>like AdaGrad, but forgets old gradients</td>
 *         <td>0.001</td></tr>
 *     <tr><th scope="row">{@code ADAM}</th>
 *         <td>RMSprop plus momentum</td><td>0.001</td></tr>
 *     <tr><th scope="row">{@code ADADELTA}</th>
 *         <td>experimental; ignores the learning rate</td>
 *         <td>none</td></tr>
 *   </tbody>
 * </table>
 *
 * <p>You choose an optimizer on the trainer; it creates one optimizer per
 * layer when training starts:
 * <pre>{@code
 * net.getTrainer()
 *    .setOptimizer(OptimizerType.ADAM)
 *    .setLearningRate(0.001f);
 * net.train(trainingSet);
 * }</pre>
 *
 * <p>Two things to know:
 * <ul>
 *   <li><b>Each optimizer belongs to one layer</b> and keeps state for
 *       each of its weights (the previous step, or averages of past
 *       gradients). Every call to {@code train} replaces the optimizers,
 *       so that state starts again. With {@code ADAM} and {@code RMSPROP},
 *       a second call to {@code train} on the same network currently
 *       makes the weights {@code NaN}; see those classes.
 *   <li><b>In batch mode, every sample of a batch counts as a separate
 *       step.</b> Optimizers other than SGD then take steps that grow
 *       with the batch size; see the {@code @implNote} of each class.
 * </ul>
 *
 * @since 4.0.0
 */
package deepnetts.net.train.opt;
