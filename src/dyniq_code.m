%% MODEL-BASED REINFORCEMENT LEARNING
% Comparative Analysis: Q-Learning vs Dyna-Q
% Includes multiple runs, planning-step analysis,
% statistical evaluation, and policy visualization.

clc;
clear;
close all;

rng(42);  % Reproducibility

%% 1. ENVIRONMENT PARAMETERS

gridSize = 10;
numStates = gridSize * gridSize;
numActions = 4;  % 1: Up, 2: Down, 3: Left, 4: Right

startState = 1;
goalState = numStates;

% Two obstacle walls with gaps to ensure a valid path.
wall1Rows = [1:4 6:10];
wall2Rows = [1:7 9:10];

obstacles = [
    sub2ind([gridSize gridSize], wall1Rows, ...
    4 * ones(size(wall1Rows))), ...
    sub2ind([gridSize gridSize], wall2Rows, ...
    7 * ones(size(wall2Rows)))
];

obstacles = obstacles(:)';

%% 2. HYPERPARAMETERS

alpha = 0.1;            % Learning rate
gamma = 0.95;           % Discount factor
epsilon = 0.1;          % Exploration probability

planningConfigurations = [0 5 10 20 50];

numRuns = 30;
numEpisodes = 200;
maxSteps = 500;

numConfigurations = length(planningConfigurations);

% 0 planning steps represents standard Q-Learning.
% All other configurations represent Dyna-Q.

%% 3. INITIALIZE PERFORMANCE TRACKERS

% Dimensions: Runs x Episodes x Configurations

episodeRewards = zeros(numRuns, numEpisodes, numConfigurations);

episodeSteps = zeros(numRuns, numEpisodes, numConfigurations);

successTracker = zeros(numRuns, numEpisodes, numConfigurations);

startStateValues = zeros(numRuns, numEpisodes, numConfigurations);

cumulativeRealSteps = zeros(numRuns, numEpisodes, numConfigurations);

% Store a representative final Q-table for policy visualization.
representativeQ = zeros(numStates, numActions);

%% 4. EXPERIMENTAL LOOP

fprintf('\n============================================\n');
fprintf('     DYNA-Q EXPERIMENTAL FRAMEWORK\n');
fprintf('============================================\n');

for config = 1:numConfigurations

    planningSteps = planningConfigurations(config);

    fprintf('\nPlanning Steps: %d\n', planningSteps);

    for run = 1:numRuns

        % Initialize Q-table and internal model.
        Q = zeros(numStates, numActions);

        modelNextState = zeros(numStates, numActions);
        modelReward = zeros(numStates, numActions);
        modelDone = false(numStates, numActions);

        modelSeen = false(numStates, numActions);

        totalRealSteps = 0;

        for ep = 1:numEpisodes

            currentState = startState;

            steps = 0;
            episodeReward = 0;
            reachedGoal = false;

            %% 4A. REAL ENVIRONMENT INTERACTION

            while currentState ~= goalState && steps < maxSteps

                % Epsilon-greedy action selection.
                action = selectAction(Q, currentState, epsilon);

                % Execute action in the environment.
                [nextState, reward] = stepEnv( ...
                    currentState, action, gridSize, ...
                    goalState, obstacles);

                done = (nextState == goalState);

                % Direct Q-learning update.
                if done
                    target = reward;
                else
                    target = reward + gamma * max(Q(nextState, :));
                end

                Q(currentState, action) = ...
                    Q(currentState, action) + ...
                    alpha * (target - Q(currentState, action));

                %% 4B. LEARN THE ENVIRONMENT MODEL

                modelNextState(currentState, action) = nextState;
                modelReward(currentState, action) = reward;
                modelDone(currentState, action) = done;

                modelSeen(currentState, action) = true;

                %% 4C. DYNA-Q PLANNING PHASE

                % Randomly sample previously observed state-action pairs.
                observedPairs = find(modelSeen);

                for p = 1:planningSteps

                    randomIndex = randi(length(observedPairs));

                    sampledIndex = observedPairs(randomIndex);

                    [sPlan, aPlan] = ind2sub( ...
                        [numStates numActions], sampledIndex);

                    sPrimePlan = modelNextState(sPlan, aPlan);
                    rPlan = modelReward(sPlan, aPlan);
                    donePlan = modelDone(sPlan, aPlan);

                    % Simulated Bellman update.
                    if donePlan
                        planningTarget = rPlan;
                    else
                        planningTarget = rPlan + ...
                            gamma * max(Q(sPrimePlan, :));
                    end

                    Q(sPlan, aPlan) = Q(sPlan, aPlan) + ...
                        alpha * (planningTarget - Q(sPlan, aPlan));

                end

                %% 4D. UPDATE EPISODE TRACKERS

                currentState = nextState;

                steps = steps + 1;
                totalRealSteps = totalRealSteps + 1;

                episodeReward = episodeReward + reward;

            end

            reachedGoal = (currentState == goalState);

            %% 4E. RECORD PERFORMANCE METRICS

            episodeRewards(run, ep, config) = episodeReward;

            episodeSteps(run, ep, config) = steps;

            successTracker(run, ep, config) = reachedGoal;

            cumulativeRealSteps(run, ep, config) = totalRealSteps;

            startStateValues(run, ep, config) = ...
                max(Q(startState, :));

        end

        % Save one representative learned policy.
        if run == 1 && config == 3
            representativeQ = Q;
        end

        if mod(run, 10) == 0
            fprintf('Planning %d | Completed run %d/%d\n', ...
                planningSteps, run, numRuns);
        end

    end

end

fprintf('\nAll experiments completed successfully.\n');

%% 5. STATISTICAL ANALYSIS

meanRewards = zeros(numEpisodes, numConfigurations);
meanSteps = zeros(numEpisodes, numConfigurations);
meanSuccess = zeros(numEpisodes, numConfigurations);
meanStartValue = zeros(numEpisodes, numConfigurations);

stdRewards = zeros(numEpisodes, numConfigurations);

for config = 1:numConfigurations

    meanRewards(:, config) = ...
        squeeze(mean(episodeRewards(:, :, config), 1));

    meanSteps(:, config) = ...
        squeeze(mean(episodeSteps(:, :, config), 1));

    meanSuccess(:, config) = ...
        squeeze(mean(successTracker(:, :, config), 1));

    meanStartValue(:, config) = ...
        squeeze(mean(startStateValues(:, :, config), 1));

    stdRewards(:, config) = ...
        squeeze(std(episodeRewards(:, :, config), 0, 1));

end

% Approximate 95% confidence intervals.
rewardCI = 1.96 * stdRewards / sqrt(numRuns);

%% 6. PLOT 1: LEARNING EFFICIENCY

figure('Name', 'Learning Efficiency', 'Color', 'w');

hold on;

colors = lines(numConfigurations);

for config = 1:numConfigurations

    plotMeanCI( ...
        1:numEpisodes, ...
        episodeSteps(:, :, config), ...
        colors(config, :));

end

title('1. Learning Efficiency: Steps per Episode');
xlabel('Episodes');
ylabel('Average Steps to Reach Goal');

legend(compose('Planning Steps = %d', ...
    planningConfigurations), 'Location', 'best');

grid on;
hold off;

%% 7. PLOT 2: SAMPLE COMPLEXITY

figure('Name', 'Sample Complexity', 'Color', 'w');

hold on;

for config = 1:numConfigurations

    avgRealSteps = mean( ...
        cumulativeRealSteps(:, :, config), 1);

    avgCumulativeReward = mean( ...
        cumsum(episodeRewards(:, :, config), 2), 1);

    plot(avgRealSteps, avgCumulativeReward, ...
        'LineWidth', 2, ...
        'Color', colors(config, :));

end

title('2. Sample Complexity: Reward vs Real Interactions');

xlabel('Cumulative Real Environment Steps');
ylabel('Cumulative Reward');

legend(compose('Planning Steps = %d', ...
    planningConfigurations), 'Location', 'best');

grid on;
hold off;

%% 8. PLOT 3: PLANNING-BASED PERFORMANCE

figure('Name', 'Planning Performance', 'Color', 'w');

hold on;

for config = 1:numConfigurations

    plotMeanCI( ...
        1:numEpisodes, ...
        startStateValues(:, :, config), ...
        colors(config, :));

end

title('3. Planning Performance: Start State Value');

xlabel('Episodes');
ylabel('Maximum Q-Value of Start State');

legend(compose('Planning Steps = %d', ...
    planningConfigurations), 'Location', 'best');

grid on;
hold off;

%% 9. PLOT 4: SUCCESS RATE

figure('Name', 'Success Rate', 'Color', 'w');

hold on;

for config = 1:numConfigurations

    plot(1:numEpisodes, ...
        meanSuccess(:, config) * 100, ...
        'LineWidth', 2, ...
        'Color', colors(config, :));

end

title('4. Goal Achievement Success Rate');

xlabel('Episodes');
ylabel('Successful Episodes (%)');

ylim([0 105]);

legend(compose('Planning Steps = %d', ...
    planningConfigurations), 'Location', 'best');

grid on;
hold off;

%% 10. PLOT 5: PLANNING STEPS VS PERFORMANCE

% Evaluate performance using the final 20 episodes.

evaluationWindow = 20;

finalReward = zeros(numConfigurations, 1);
finalSteps = zeros(numConfigurations, 1);
finalSuccess = zeros(numConfigurations, 1);
finalInteractions = zeros(numConfigurations, 1);

for config = 1:numConfigurations

    finalReward(config) = mean( ...
        reshape(episodeRewards(:, ...
        end-evaluationWindow+1:end, config), [], 1));

    finalSteps(config) = mean( ...
        reshape(episodeSteps(:, ...
        end-evaluationWindow+1:end, config), [], 1));

    finalSuccess(config) = mean( ...
        reshape(successTracker(:, ...
        end-evaluationWindow+1:end, config), [], 1)) * 100;

    finalInteractions(config) = mean( ...
        cumulativeRealSteps(:, end, config));

end

figure('Name', 'Planning Step Analysis', 'Color', 'w');

subplot(1, 2, 1);

bar(planningConfigurations, finalReward, ...
    'FaceColor', [0.2 0.55 0.8]);

title('Average Final Episode Reward');
xlabel('Planning Steps');
ylabel('Average Reward');
grid on;

subplot(1, 2, 2);

bar(planningConfigurations, finalSuccess, ...
    'FaceColor', [0.3 0.7 0.4]);

title('Final Goal Achievement Rate');
xlabel('Planning Steps');
ylabel('Success Rate (%)');

ylim([0 105]);
grid on;

%% 11. PLOT 6: LEARNED POLICY VISUALIZATION

figure('Name', 'Learned Policy', 'Color', 'w');

plotPolicy(representativeQ, gridSize, ...
    startState, goalState, obstacles);

title('Learned Dyna-Q Policy (10 Planning Steps)');

%% 12. TABLE 1: EFFICIENCY

Configuration = planningConfigurations';

Average_Steps = finalSteps;

EfficiencyTable = table( ...
    Configuration, Average_Steps);

disp(' ');
disp('=========================================');
disp(' TABLE 1: LEARNING EFFICIENCY');
disp('=========================================');

disp(EfficiencyTable);

%% 13. TABLE 2: SAMPLE COMPLEXITY

Average_Real_Interactions = finalInteractions;

SampleComplexityTable = table( ...
    Configuration, Average_Real_Interactions);

disp(' ');
disp('=========================================');
disp(' TABLE 2: SAMPLE COMPLEXITY');
disp('=========================================');

disp(SampleComplexityTable);

%% 14. TABLE 3: PLANNING PERFORMANCE

Average_Final_Reward = finalReward;

PlanningPerformanceTable = table( ...
    Configuration, Average_Final_Reward);

disp(' ');
disp('=========================================');
disp(' TABLE 3: PLANNING PERFORMANCE');
disp('=========================================');

disp(PlanningPerformanceTable);

%% 15. TABLE 4: SUCCESS RATE

Success_Rate_Percent = finalSuccess;

SuccessTable = table( ...
    Configuration, Success_Rate_Percent);

disp(' ');
disp('=========================================');
disp(' TABLE 4: SUCCESS RATE');
disp('=========================================');

disp(SuccessTable);

%% 16. SUMMARY OF EXPERIMENTS

fprintf('\n=========================================\n');
fprintf('       EXPERIMENT SUMMARY\n');
fprintf('=========================================\n');

fprintf('Grid Size: %d x %d\n', gridSize, gridSize);
fprintf('Number of Runs: %d\n', numRuns);
fprintf('Episodes per Run: %d\n', numEpisodes);
fprintf('Maximum Steps per Episode: %d\n', maxSteps);

fprintf('\nPlanning Configuration Results:\n');

for config = 1:numConfigurations

    fprintf(['Planning Steps: %2d | Reward: %8.3f | ' ...
        'Steps: %7.2f | Success: %6.2f%%\n'], ...
        planningConfigurations(config), ...
        finalReward(config), ...
        finalSteps(config), ...
        finalSuccess(config));

end

fprintf('\n=========================================\n');
fprintf('          END OF EXPERIMENT\n');
fprintf('=========================================\n');

%% =========================================================
%                  HELPER FUNCTIONS
% ==========================================================

%% ACTION SELECTION: EPSILON-GREEDY WITH RANDOM TIE BREAKING

function action = selectAction(Q, state, epsilon)

    if rand < epsilon

        action = randi(size(Q, 2));

    else

        qValues = Q(state, :);

        bestValue = max(qValues);

        % Randomly select among equally valued actions.
        bestActions = find(abs(qValues - bestValue) < 1e-10);

        action = bestActions(randi(length(bestActions)));

    end

end

%% ENVIRONMENT DYNAMICS

function [nextState, reward] = stepEnv( ...
    state, action, gridSize, goalState, obstacles)

    [row, col] = ind2sub([gridSize gridSize], state);

    % Four possible actions.
    switch action

        case 1  % Up
            row = max(1, row - 1);

        case 2  % Down
            row = min(gridSize, row + 1);

        case 3  % Left
            col = max(1, col - 1);

        case 4  % Right
            col = min(gridSize, col + 1);

    end

    potentialNextState = sub2ind( ...
        [gridSize gridSize], row, col);

    % Obstacle collision: remain in the current state.
    if ismember(potentialNextState, obstacles)

        nextState = state;

    else

        nextState = potentialNextState;

    end

    % Reward structure.
    if nextState == goalState

        reward = 20;

    else

        reward = -1;

    end

end

%% PLOT MEAN WITH 95% CONFIDENCE INTERVAL

function plotMeanCI(x, data, color)

    avg = mean(data, 1);

    stdDev = std(data, 0, 1);

    ci = 1.96 * stdDev / sqrt(size(data, 1));

    avg = reshape(avg, 1, []);
    ci = reshape(ci, 1, []);

    fill([x fliplr(x)], ...
        [avg-ci fliplr(avg+ci)], ...
        color, ...
        'FaceAlpha', 0.15, ...
        'EdgeColor', 'none', ...
        'HandleVisibility', 'off');

    plot(x, avg, ...
        'Color', color, ...
        'LineWidth', 2);

end

%% LEARNED POLICY VISUALIZATION

function plotPolicy(Q, gridSize, startState, goalState, obstacles)

    % Map values:
    % 0 = Free cell
    % 1 = Obstacle
    % 2 = Start
    % 3 = Goal

    environmentMap = zeros(gridSize);

    environmentMap(obstacles) = 1;
    environmentMap(startState) = 2;
    environmentMap(goalState) = 3;

    imagesc(environmentMap);

    colormap([ ...
        1.00 1.00 1.00; ...
        0.25 0.25 0.25; ...
        0.20 0.65 0.90; ...
        0.20 0.75 0.30]);

    axis equal tight;
    set(gca, 'YDir', 'reverse');

    hold on;

    actionSymbols = {'↑', '↓', '←', '→'};

    for state = 1:gridSize*gridSize

        if state == startState || ...
                state == goalState || ...
                ismember(state, obstacles)

            continue;

        end

        [row, col] = ind2sub([gridSize gridSize], state);

        [~, bestAction] = max(Q(state, :));

        text(col, row, actionSymbols{bestAction}, ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'middle', ...
            'FontSize', 14, ...
            'FontWeight', 'bold');

    end

    [startRow, startCol] = ind2sub( ...
        [gridSize gridSize], startState);

    [goalRow, goalCol] = ind2sub( ...
        [gridSize gridSize], goalState);

    text(startCol, startRow, 'S', ...
        'HorizontalAlignment', 'center', ...
        'FontWeight', 'bold', ...
        'FontSize', 12);

    text(goalCol, goalRow, 'G', ...
        'HorizontalAlignment', 'center', ...
        'FontWeight', 'bold', ...
        'FontSize', 12);

    xticks(1:gridSize);
    yticks(1:gridSize);

    xlabel('Grid Columns');
    ylabel('Grid Rows');

    grid on;
    set(gca, 'GridColor', [0.7 0.7 0.7]);

    hold off;

end

%% 6. DIRECT COMPARISON: Q-LEARNING VS DYNA-Q

% Configuration indices
qIndex = 1;       % 0 planning steps
dynaIndex = 3;    % 10 planning steps

episodes = 1:numEpisodes;

% Calculate mean performance
qSteps = meanSteps(:, qIndex);
dynaSteps = meanSteps(:, dynaIndex);

qRewards = meanRewards(:, qIndex);
dynaRewards = meanRewards(:, dynaIndex);

qSuccess = meanSuccess(:, qIndex) * 100;
dynaSuccess = meanSuccess(:, dynaIndex) * 100;

%% CHART 1: LEARNING EFFICIENCY

figure('Name', 'Q-Learning vs Dyna-Q Efficiency', ...
    'Color', 'w');

hold on;

plot(episodes, qSteps, 'b-', ...
    'LineWidth', 2);

plot(episodes, dynaSteps, 'r-', ...
    'LineWidth', 2);

title('Q-Learning vs Dyna-Q: Learning Efficiency');

xlabel('Episodes');
ylabel('Average Steps per Episode');

legend('Q-Learning', 'Dyna-Q (10 Planning Steps)', ...
    'Location', 'best');

grid on;
hold off;

%% CHART 2: CUMULATIVE REWARD

figure('Name', 'Q-Learning vs Dyna-Q Reward', ...
    'Color', 'w');

hold on;

plot(episodes, cumsum(qRewards), 'b-', ...
    'LineWidth', 2);

plot(episodes, cumsum(dynaRewards), 'r-', ...
    'LineWidth', 2);

title('Q-Learning vs Dyna-Q: Cumulative Reward');

xlabel('Episodes');
ylabel('Cumulative Reward');

legend('Q-Learning', 'Dyna-Q (10 Planning Steps)', ...
    'Location', 'best');

grid on;
hold off;

%% CHART 3: SAMPLE EFFICIENCY

figure('Name', 'Q-Learning vs Dyna-Q Sample Efficiency', ...
    'Color', 'w');

hold on;

qInteractions = mean( ...
    cumulativeRealSteps(:, :, qIndex), 1);

dynaInteractions = mean( ...
    cumulativeRealSteps(:, :, dynaIndex), 1);

plot(qInteractions, cumsum(qRewards), ...
    'b-', 'LineWidth', 2);

plot(dynaInteractions, cumsum(dynaRewards), ...
    'r-', 'LineWidth', 2);

title('Q-Learning vs Dyna-Q: Sample Efficiency');

xlabel('Real Environment Interactions');
ylabel('Cumulative Reward');

legend('Q-Learning', 'Dyna-Q (10 Planning Steps)', ...
    'Location', 'best');

grid on;
hold off;

%% CHART 4: SUCCESS RATE

figure('Name', 'Q-Learning vs Dyna-Q Success Rate', ...
    'Color', 'w');

hold on;

plot(episodes, qSuccess, 'b-', ...
    'LineWidth', 2);

plot(episodes, dynaSuccess, 'r-', ...
    'LineWidth', 2);

title('Q-Learning vs Dyna-Q: Goal Achievement');

xlabel('Episodes');
ylabel('Success Rate (%)');

ylim([0 105]);

legend('Q-Learning', 'Dyna-Q (10 Planning Steps)', ...
    'Location', 'best');

grid on;
hold off;

%% CHART 5: FINAL PERFORMANCE COMPARISON

figure('Name', 'Final Algorithm Comparison', ...
    'Color', 'w');

finalQReward = mean(qRewards(end-19:end));
finalDynaReward = mean(dynaRewards(end-19:end));

finalQSteps = mean(qSteps(end-19:end));
finalDynaSteps = mean(dynaSteps(end-19:end));

finalQSuccess = mean(qSuccess(end-19:end));
finalDynaSuccess = mean(dynaSuccess(end-19:end));

comparisonData = [
    finalQReward, finalDynaReward;
    finalQSteps, finalDynaSteps;
    finalQSuccess, finalDynaSuccess
];

subplot(1,3,1);

bar(comparisonData(1,:), 'FaceColor', 'flat');
title('Average Reward');
xticklabels({'Q-Learning','Dyna-Q'});
grid on;

subplot(1,3,2);

bar(comparisonData(2,:), 'FaceColor', 'flat');
title('Average Steps');
xticklabels({'Q-Learning','Dyna-Q'});
grid on;

subplot(1,3,3);

bar(comparisonData(3,:), 'FaceColor', 'flat');
title('Success Rate (%)');
xticklabels({'Q-Learning','Dyna-Q'});
grid on;

%% CONVERGENCE ANALYSIS

successThreshold = 0.90;
windowSize = 10;

qConvergenceEpisode = NaN;
dynaConvergenceEpisode = NaN;

for ep = 1:numEpisodes-windowSize+1

    qWindow = mean(qSuccess(ep:ep+windowSize-1));

    dynaWindow = mean(dynaSuccess(ep:ep+windowSize-1));

    if isnan(qConvergenceEpisode) && ...
            qWindow >= successThreshold * 100

        qConvergenceEpisode = ep;

    end

    if isnan(dynaConvergenceEpisode) && ...
            dynaWindow >= successThreshold * 100

        dynaConvergenceEpisode = ep;

    end

end

fprintf('\n===== CONVERGENCE COMPARISON =====\n');

fprintf('Q-Learning convergence: Episode %.0f\n', ...
    qConvergenceEpisode);

fprintf('Dyna-Q convergence: Episode %.0f\n', ...
    dynaConvergenceEpisode);

