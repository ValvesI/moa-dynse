package moa.classifiers.incades;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

import com.github.javacliparser.FloatOption;
import com.github.javacliparser.IntOption;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;

import moa.capabilities.CapabilitiesHandler;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.Classifier;
import moa.classifiers.MultiClassClassifier;
import moa.classifiers.core.driftdetection.ChangeDetector;
import moa.classifiers.core.driftdetection.RDDM;
import moa.classifiers.dynse.Dynse;
import moa.classifiers.dynse.classification.ClassificationEngine;
import moa.classifiers.dynse.classification.KnoraEliminate;
import moa.classifiers.dynse.pruning.AgePruningEngine;
import moa.classifiers.dynse.pruning.PruningEngine;
import moa.classifiers.incades.neighboursearch.KDTreeCanberra;
import moa.core.Measurement;
import moa.options.ClassOption;

/** Incremental Adaptive Dynamic Ensemble Selection for data streams. */
public class IncADES extends AbstractClassifier implements MultiClassClassifier, CapabilitiesHandler {

    private static final long serialVersionUID = 1L;

    public ClassOption classificationEngineOption = new ClassOption("classificationEngine", 'c',
            "Classification engine used to select the classifier ensemble.",
            ClassificationEngine.class, KnoraEliminate.class.getName());

    public ClassOption pruningEngineOption = new ClassOption("pruningEngine", 'p',
            "Pruning engine used to maintain the classifier pool.",
            PruningEngine.class, AgePruningEngine.class.getName());

    public ClassOption baseClassifierOption = new ClassOption("baseClassifier", 'b',
            "Base classifier to train.", Classifier.class, "trees.HoeffdingTree");

    public IntOption kOption = new IntOption("k", 'k',
            "Number of nearest neighbours used to estimate classifier competence.", 5, 1, Integer.MAX_VALUE);
    public IntOption mOption = new IntOption("m", 'm',
            "Maximum number of instances retained in the dynamic-selection evaluation dataset.",
            1000000, 1, Integer.MAX_VALUE);
    public IntOption dOption = new IntOption("d", 'd', "Maximum number of classifiers in the pool.",
            75, 1, Integer.MAX_VALUE);
    public IntOption trainSizeOption = new IntOption("trainSize", 'n',
            "Maximum number of instances used to train each classifier.", 200, 1, Integer.MAX_VALUE);
    public FloatOption overlapThresholdOption = new FloatOption("overlapThreshold", 'o',
            "Minimum majority-class proportion in the neighbourhood required to bypass dynamic selection.",
            0.8, 0.0, 1.0);

    private final List<Integer> detectionPoints = new ArrayList<>();
    private final List<Classifier> pool = new ArrayList<>();

    private Instances accuracyEstimationWindow;
    private Map<Instance, Dynse.MappedCompetence> competenceMap;
    private KDTreeCanberra nnSearch;
    private ChangeDetector changeDetector;
    private ClassificationEngine classificationEngine;
    private PruningEngine pruningEngine;
    private Classifier incompleteClassifier;
    private int trainingCount;
    private int instancesSeen;
    private int changesDetected;
    private int warningLevel;
    private boolean warning;
    private boolean changeDetected;

    @Override
    public String getPurposeString() {
        return "Incremental Adaptive Dynamic Ensemble Selection for data streams.";
    }

    @Override
    public void resetLearningImpl() {
        this.classificationEngine = (ClassificationEngine) getPreparedClassOption(this.classificationEngineOption);
        this.pruningEngine = (PruningEngine) getPreparedClassOption(this.pruningEngineOption);
        this.changeDetector = new RDDM();
        this.accuracyEstimationWindow = null;
        this.competenceMap = new IdentityHashMap<>();
        this.nnSearch = null;
        this.incompleteClassifier = null;
        this.pool.clear();
        this.detectionPoints.clear();
        this.trainingCount = 0;
        this.instancesSeen = 0;
        this.changesDetected = 0;
        this.warningLevel = 0;
        this.warning = false;
        this.changeDetected = false;
    }

    @Override
    public void trainOnInstanceImpl(Instance instance) {
        initialiseWindow(instance);
        updateDriftDetector(instance);
        addToWindow(instance);

        if (this.changeDetector.getWarningZone() && !this.warning) {
            this.warning = true;
            this.warningLevel = this.instancesSeen;
        }

        if (this.pool.isEmpty() || isChangeDetected()) {
            addNewIncrementalClassifier(instance);
        } else {
            updateIncADES(instance);
        }

        if (this.changeDetected && this.warningLevel != this.instancesSeen) {
            handleDetectedChange();
        }
        if (!this.changeDetector.getWarningZone() && this.warning) {
            this.warning = false;
            this.warningLevel = 0;
        }
        this.trainingCount++;
        this.instancesSeen++;
    }

    @Override
    public double[] getVotesForInstance(Instance instance) {
        if (this.pool.isEmpty()) {
            return new double[instance.numClasses()];
        }
        if (this.accuracyEstimationWindow == null || this.accuracyEstimationWindow.numInstances() == 0) {
            return this.pool.get(this.pool.size() - 1).getVotesForInstance(instance);
        }
        try {
            ensureNeighbourSearch();
            int neighbours = Math.min(this.kOption.getValue(), this.accuracyEstimationWindow.numInstances());
            Instances neighbourhood = this.nnSearch.kNearestNeighbours(instance, neighbours);
            double[] neighbourhoodClassVotes = getNeighbourhoodClassVotes(neighbourhood, instance.numClasses());
            if (majorityClassProportion(neighbourhoodClassVotes, neighbourhood.numInstances())
                    >= this.overlapThresholdOption.getValue()) {
                return neighbourhoodClassVotes;
            }
            return this.classificationEngine.classify(instance, this.nnSearch, this.competenceMap,
                    this.pool, this.kOption.getValue(), getIncompleteClassifier());
        } catch (Exception exception) {
            throw new IllegalStateException("Unable to classify instance with IncADES.", exception);
        }
    }

    private void initialiseWindow(Instance instance) {
        if (this.accuracyEstimationWindow == null) {
            this.accuracyEstimationWindow = new Instances(instance.dataset(), this.mOption.getValue());
            this.accuracyEstimationWindow.setClassIndex(instance.classIndex());
            this.nnSearch = new KDTreeCanberra();
            this.nnSearch.attachTo(this.accuracyEstimationWindow);
        }
    }

    private void updateDriftDetector(Instance instance) {
        if (!this.pool.isEmpty()) {
            this.changeDetector.input(correctlyClassifies(instance) ? 0.0 : 1.0);
        }
    }

    private void addToWindow(Instance instance) {
        this.accuracyEstimationWindow.add(instance);
        Instance storedInstance = this.accuracyEstimationWindow.instance(
                this.accuracyEstimationWindow.numInstances() - 1);
        updateCompetenceMapForInstance(storedInstance);
        this.nnSearch.addInstance(storedInstance);
        if (this.accuracyEstimationWindow.numInstances() > this.mOption.getValue()) {
            Instance removedInstance = this.accuracyEstimationWindow.instance(0);
            this.accuracyEstimationWindow.delete(0);
            this.nnSearch.removeInstance(removedInstance);
            this.competenceMap.remove(removedInstance);
        }
    }

    private void updateIncADES(Instance instance) {
        if (this.incompleteClassifier == null
                || this.trainingCount >= this.trainSizeOption.getValue()) {
            addNewIncrementalClassifier(instance);
        } else {
            this.incompleteClassifier.trainOnInstance(instance);
        }
    }

    private void addNewIncrementalClassifier(Instance instance) {
        Classifier previousIncompleteClassifier = getIncompleteClassifier();
        Classifier classifier = ((Classifier) getPreparedClassOption(this.baseClassifierOption)).copy();
        classifier.resetLearning();
        classifier.trainOnInstance(instance);
        List<Classifier> poolBeforePruning = new ArrayList<>(this.pool);
        this.pruningEngine.prune(this.pool, this.accuracyEstimationWindow,
                classifier, this.dOption.getValue());
        removePrunedClassifiersFromCompetenceMap(poolBeforePruning);
        boolean newClassifierAccepted = this.pool.contains(classifier);
        if (newClassifierAccepted && previousIncompleteClassifier != null
                && this.pool.contains(previousIncompleteClassifier)) {
            mapClassifierCompetence(previousIncompleteClassifier);
        }
        this.incompleteClassifier = newClassifierAccepted
                ? classifier
                : (this.pool.contains(previousIncompleteClassifier) ? previousIncompleteClassifier : null);
        this.trainingCount = 0;
    }

    private boolean isChangeDetected() {
        if (!this.changeDetector.getChange()) {
            return false;
        }
        this.changeDetected = true;
        return true;
    }

    private void handleDetectedChange() {
        this.changeDetector.resetLearning();
        shrinkAccuracyEstimationWindow();
        this.warning = false;
        this.warningLevel = 0;
        this.changesDetected++;
        this.changeDetected = false;
        this.detectionPoints.add(this.instancesSeen);
        this.trainingCount = 0;
    }

    private void shrinkAccuracyEstimationWindow() {
        int retainedInstances = this.instancesSeen - this.warningLevel;
        if (retainedInstances < 5 || retainedInstances == this.instancesSeen) {
            retainedInstances = 5;
        }
        while (this.accuracyEstimationWindow.numInstances() > retainedInstances) {
            Instance removedInstance = this.accuracyEstimationWindow.instance(0);
            this.accuracyEstimationWindow.delete(0);
            this.nnSearch.removeInstance(removedInstance);
            this.competenceMap.remove(removedInstance);
        }
    }

    private void ensureNeighbourSearch() {
        if (this.nnSearch == null) {
            throw new IllegalStateException("The neighbour search has not been initialised.");
        }
    }

    private Classifier getIncompleteClassifier() {
        return this.incompleteClassifier;
    }

    private void updateCompetenceMapForInstance(Instance instance) {
        Dynse.MappedCompetence mappedCompetence = new Dynse.MappedCompetence(instance);
        this.competenceMap.put(instance, mappedCompetence);
        Classifier incompleteClassifier = getIncompleteClassifier();
        for (Classifier classifier : this.pool) {
            if (classifier != incompleteClassifier && classifier.correctlyClassifies(instance)) {
                mappedCompetence.addClassifier(classifier);
            }
        }
    }

    private void mapClassifierCompetence(Classifier classifier) {
        for (Dynse.MappedCompetence mappedCompetence : this.competenceMap.values()) {
            if (classifier.correctlyClassifies(mappedCompetence.getInstance())) {
                mappedCompetence.addClassifier(classifier);
            }
        }
    }

    private void removePrunedClassifiersFromCompetenceMap(List<Classifier> previousPool) {
        for (Classifier classifier : previousPool) {
            if (!this.pool.contains(classifier)) {
                for (Dynse.MappedCompetence mappedCompetence : this.competenceMap.values()) {
                    mappedCompetence.removeClassifier(classifier);
                }
            }
        }
    }

    private double[] getNeighbourhoodClassVotes(Instances neighbourhood, int numClasses) {
        double[] votes = new double[numClasses];
        for (int i = 0; i < neighbourhood.numInstances(); i++) {
            int classIndex = (int) neighbourhood.instance(i).classValue();
            votes[classIndex]++;
        }
        return votes;
    }

    private double majorityClassProportion(double[] classVotes, int neighbourhoodSize) {
        double majorityCount = 0.0;
        for (double classVote : classVotes) {
            majorityCount = Math.max(majorityCount, classVote);
        }
        return majorityCount / neighbourhoodSize;
    }

    public int getNumChangesDetected() { return this.changesDetected; }
    public int getNumRebuilds() { return this.nnSearch == null ? 0 : this.nnSearch.getNumRebuilds(); }

    @Override
    protected Measurement[] getModelMeasurementsImpl() {
        return new Measurement[] {
                new Measurement("pool size", this.pool.size()),
                new Measurement("changes detected", this.changesDetected),
                new Measurement("neighbour-search rebuilds", getNumRebuilds())
        };
    }

    @Override
    public void getModelDescription(StringBuilder out, int indent) {
        String prefix = new String(new char[indent]).replace('\0', ' ');
        out.append(prefix).append("IncADES\n");
        out.append(prefix).append("  pool size: ").append(this.pool.size()).append('\n');
        out.append(prefix).append("  changes detected: ").append(this.changesDetected).append('\n');
    }

    @Override
    public boolean isRandomizable() { return false; }
}
